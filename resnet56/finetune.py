"""
Recovery fine-tuning of a pruned (physically smaller) WRN, identical for all
methods and ablation rows; then full evaluation on val and test.

  L_rec = CE + beta_rec * SB-ECE
  As in the official fine-tune notebook: 40 epochs 1-cycle LR 1e-3 -> 1e-2 -> 1e-3,
  then 10 epochs at 1e-3; SGD momentum 0.9, weight decay 5e-4, batch 64.
  The FINAL epoch is kept (no best-checkpoint pick).

  python finetune.py --ckpt runs/prune/gd_seed0/pruned_flops80.pt --beta-rec 0 \
      --out runs/ft/gd_seed0/flops80_brec0

Writes metrics.json with val / test / temperature-scaled test metrics,
MACs, params and latency. Use the VAL numbers to pick beta_rec; report TEST.
Works for any checkpoint written by train_dense.py, gd_prune.py or finetune.py
(GD, Ours, and the dense model itself).
"""
import argparse
import gc
import os

import torch
import torch.nn.functional as F

from common import (build_wrn, sb_ece, triangle_lr, get_loaders, set_seed,
                    full_evaluation, count_macs, measure_latency, save_json,
                    atomic_torch_save, split_val)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default="./data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=None, help="default: the dense seed of the checkpoint")
    ap.add_argument("--source", default=None, choices=["hf", "torchvision"],
                    help="default: same source as the checkpoint")
    ap.add_argument("--dataset", default=None, help="only needed if the checkpoint lacks it")
    ap.add_argument("--beta-rec", type=float, default=0.0)
    ap.add_argument("--sb-bins", type=int, default=15)
    ap.add_argument("--sb-temp", type=float, default=0.01)
    ap.add_argument("--sb-p", type=int, default=2)
    ap.add_argument("--cal-size", type=int, default=0,
                    help="held-out calibration split: this many training images get NO cross-entropy; "
                         "the SB-ECE term is computed on batches from them instead of the training batch")
    ap.add_argument("--cal-batch", type=int, default=128)
    ap.add_argument("--cal-from-val", action="store_true",
                    help="feasibility test: compute the SB-ECE term on the VALIDATION images (never trained on, "
                         "also not by the dense model). Test metrics stay clean; this run's val metrics and "
                         "temperature fit are then not independent.")
    ap.add_argument("--cal-val-half", action="store_true",
                    help="FINAL version: SB-ECE term on a fixed half of the validation set (2,500 images); "
                         "val metrics, beta selection, TS and IR use only the other half")
    ap.add_argument("--epochs", type=int, default=40, help="1-cycle epochs (official 40)")
    ap.add_argument("--extra-epochs", type=int, default=10,
                    help="extra epochs at constant lr-lo after the cycle (official notebook: 10)")
    ap.add_argument("--lr-lo", type=float, default=1e-3)
    ap.add_argument("--lr-hi", type=float, default=1e-2)
    ap.add_argument("--wd", type=float, default=5e-4, help="official: 5e-4 on all params")
    ap.add_argument("--batch-size", type=int, default=64, help="official fine-tune notebook: 64")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--subset", type=int, default=None)
    ap.add_argument("--no-latency", action="store_true")
    ap.add_argument("--force", action="store_true", help="re-run even if metrics.json exists")
    ap.add_argument("--no-save-model", action="store_true",
                    help="do not write finetuned.pt (metrics.json only; saves disk)")
    ap.add_argument("--resume-every", type=int, default=5,
                    help="save <out>/resume.pt every N epochs; the same command continues from it (0 = off)")
    ap.add_argument("--eval-only", action="store_true",
                    help="skip training: load <out>/finetuned.pt (saved before a crashed evaluation) and evaluate")
    args = ap.parse_args()

    if not args.force and os.path.exists(os.path.join(args.out, "metrics.json")):
        print(f"{args.out}/metrics.json exists -> skipping", flush=True)
        return

    ck = torch.load(args.ckpt, map_location="cpu")
    split_seed = ck.get("dense_seed", ck.get("seed"))
    seed = split_seed if args.seed is None else args.seed
    dataset = ck.get("dataset", args.dataset)
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, test_loader = get_loaders(
        dataset, args.data, split_seed, args.batch_size, num_workers=args.workers, subset=args.subset,
        source=args.source or ck.get("source", "hf"), cal_size=args.cal_size, cal_batch=args.cal_batch)
    cal_loader = train_loader.cal_loader
    eval_val_ds = val_loader.dataset
    if args.cal_val_half:
        if args.cal_from_val or args.cal_size:
            raise SystemExit("--cal-val-half cannot be combined with --cal-from-val / --cal-size")
        cal_half, eval_val_ds = split_val(val_loader.dataset, split_seed)
        g_cal = torch.Generator().manual_seed(split_seed + 2000)
        cal_loader = torch.utils.data.DataLoader(cal_half, batch_size=args.cal_batch, shuffle=True,
                                                 drop_last=True, generator=g_cal, num_workers=args.workers)
    if args.cal_from_val:
        g_cal = torch.Generator().manual_seed(split_seed + 2000)
        cal_loader = torch.utils.data.DataLoader(val_loader.dataset, batch_size=args.cal_batch, shuffle=True,
                                                 drop_last=True, generator=g_cal, num_workers=args.workers)

    def cal_batches():
        while True:
            for b in cal_loader:
                yield b
    cal_iter = cal_batches() if cal_loader is not None else None
    if cal_iter is not None:
        src = ("half of the validation images (other half: val metrics / selection / TS)" if args.cal_val_half
               else "the validation images") if (args.cal_from_val or args.cal_val_half) else f"a held-out split of {args.cal_size} training images"
        print(f"SB-ECE computed on {src}; cross-entropy on {len(train_loader.dataset)} images", flush=True)

    model = build_wrn(ck).to(device)
    ft_path = os.path.join(args.out, "finetuned.pt")
    if not args.eval_only and os.path.exists(ft_path) and not args.force:
        print(f"{ft_path} exists but no metrics.json (evaluation crashed) -> evaluating it, no retraining", flush=True)
        args.eval_only = True
    if args.eval_only:
        if not os.path.exists(ft_path):
            raise SystemExit(f"--eval-only: {ft_path} not found -> the training has to be rerun")
        fk = torch.load(ft_path, map_location="cpu")
        model = build_wrn(fk).to(device)
        model.load_state_dict(fk["state_dict"])
        print(f"--eval-only: loaded {ft_path}, skipping training", flush=True)

    opt = torch.optim.SGD(model.parameters(), lr=args.lr_lo, momentum=0.9, weight_decay=args.wd)
    total, step = args.epochs * len(train_loader), 0
    sb_kw = dict(n_bins=args.sb_bins, temperature=args.sb_temp, p=args.sb_p)
    # resume after a lost pod / killed process: same command, continues from <out>/resume.pt
    resume_path = os.path.join(args.out, "resume.pt")
    start_epoch = 0
    if not args.eval_only and args.resume_every > 0 and os.path.exists(resume_path):
        rk = torch.load(resume_path, map_location="cpu")
        model = build_wrn(rk["model"]).to(device)
        opt = torch.optim.SGD(model.parameters(), lr=args.lr_lo, momentum=0.9, weight_decay=args.wd)
        opt.load_state_dict(rk["opt"])
        start_epoch, step = rk["epoch"], rk["step"]
        torch.set_rng_state(rk["rng"])
        if torch.cuda.is_available() and rk.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(rk["cuda_rng"])
        print(f"RESUMING from {resume_path}: {start_epoch} epochs already done", flush=True)
    n_epochs = 0 if args.eval_only else args.epochs + args.extra_epochs
    for epoch in range(start_epoch, n_epochs):
        model.train()
        for x, y in train_loader:
            lr = triangle_lr(step, total, args.lr_lo, args.lr_hi) if step < total else args.lr_lo
            for gr in opt.param_groups:
                gr["lr"] = lr
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            if args.beta_rec > 0:
                if cal_iter is not None:  # calibration signal from images the model is not fitted on
                    xc, yc = next(cal_iter)
                    xc, yc = xc.to(device, non_blocking=True), yc.to(device, non_blocking=True)
                    loss = loss + args.beta_rec * sb_ece(model(xc), yc, **sb_kw)
                else:
                    loss = loss + args.beta_rec * sb_ece(logits, y, **sb_kw)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
        print(f"epoch {epoch + 1}/{args.epochs + args.extra_epochs} done", flush=True)
        if args.resume_every > 0 and (epoch + 1) % args.resume_every == 0 and epoch + 1 < n_epochs:
            os.makedirs(args.out, exist_ok=True)
            try:
                atomic_torch_save({"model": {"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                                             **model.arch()},
                                   "opt": opt.state_dict(), "epoch": epoch + 1, "step": step,
                                   "rng": torch.get_rng_state(),
                                   "cuda_rng": torch.cuda.get_rng_state() if torch.cuda.is_available() else None},
                                  resume_path)
                print(f"  resume point saved ({epoch + 1} epochs)", flush=True)
            except Exception as e:
                print(f"  WARNING: could not save resume point ({e})", flush=True)

    os.makedirs(args.out, exist_ok=True)
    # stop the training/calibration worker pools: they hold /dev/shm, and the evaluation
    # below used to crash with a bus error after 50 epochs because of it
    cal_iter = cal_loader = train_loader = None
    gc.collect()

    # weights FIRST (the disk is large now): a crash in the evaluation no longer loses the training;
    # rerun the same command with --eval-only to evaluate the saved weights
    saved = False
    if not args.no_save_model and not args.eval_only:
        try:
            atomic_torch_save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, **model.arch(),
                               "source_ckpt": args.ckpt, "beta_rec": args.beta_rec, "dataset": dataset,
                               "dense_seed": split_seed, "source": args.source or ck.get("source", "hf"),
                               "val_split": "sel_half" if args.cal_val_half else "full"},
                              ft_path)
            saved = True
        except Exception as e:  # e.g. disk quota exceeded
            print(f"WARNING: could not save finetuned.pt ({e}); continuing with the evaluation", flush=True)
            open(os.path.join(args.out, "MODEL_NOT_SAVED"), "w").close()

    # evaluation without worker processes -> no shared memory needed (CIFAR is in memory, so this is fast)
    ev = dict(batch_size=256, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())
    val_eval = torch.utils.data.DataLoader(eval_val_ds, **ev)
    test_eval = torch.utils.data.DataLoader(test_loader.dataset, **ev)
    metrics = full_evaluation(model, val_eval, test_eval, device, samples_dir=args.out)
    metrics.update({
        "source_ckpt": args.ckpt, "beta_rec": args.beta_rec, "beta_sel": ck.get("beta_sel"),
        "target": ck.get("target"), "macs": count_macs(model),
        "dense_macs": ck.get("dense_macs"), "flops_reduction": ck.get("flops_reduction"),
        "params": sum(p.numel() for p in model.parameters()), "arch": model.arch(),
        "args": vars(args), "val_split": "sel_half" if args.cal_val_half else "full",
        "n_val_eval": len(eval_val_ds),
    })
    if not args.no_latency:
        metrics["latency"] = [measure_latency(model, device, 1), measure_latency(model, device, 256)]
    save_json(metrics, os.path.join(args.out, "metrics.json"))
    print(metrics["test"], metrics["test_ts"], flush=True)
    if saved or args.eval_only:
        print(f"weights: {ft_path}", flush=True)
    if os.path.exists(resume_path):
        os.remove(resume_path)  # run complete: the resume point is no longer needed

if __name__ == "__main__":
    main()
