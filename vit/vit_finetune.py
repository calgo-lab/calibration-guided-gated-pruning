"""
Recovery fine-tuning for pruned ViTs (identical for GD and Ours), then full
evaluation (acc, NLL, ECE, AdaECE, Brier, temperature scaling, MACs, latency).

  python vit_finetune.py --ckpt runs/vit_prune/cifar10/gd_seed0/pruned_flops50.pt \
      --beta-rec 0 --out runs/vit_ft/cifar10/gd_seed0/f50_brec0

Defaults: 10 epochs 1-cycle LR 1e-3 -> 1e-2 -> 1e-3, then 2 epochs at 1e-3;
SGD momentum 0.9, no weight decay, grad clip 1.0, batch 128, fp16; final epoch kept.
"""
import argparse
import os

import torch
import torch.nn.functional as F

from common import sb_ece, triangle_lr, set_seed, full_evaluation, save_json, atomic_torch_save
from vit import build_vit, get_vit_loaders, vit_count_macs, vit_latency, amp_ctx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default="./data", help="ViT-only data folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--beta-rec", type=float, default=0.0)
    ap.add_argument("--sb-bins", type=int, default=15)
    ap.add_argument("--sb-temp", type=float, default=0.01)
    ap.add_argument("--sb-p", type=int, default=2)
    ap.add_argument("--cal-from-val", action="store_true",
                    help="SB-ECE term on batches of the VALIDATION images (held out from training) instead "
                         "of the training batch; val metrics / TS are then not independent")
    ap.add_argument("--cal-batch", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--extra-epochs", type=int, default=2)
    ap.add_argument("--lr-lo", type=float, default=1e-3)
    ap.add_argument("--lr-hi", type=float, default=1e-2)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=2, help="use 0 if /dev/shm is too small")
    ap.add_argument("--amp", type=int, default=1, help="1: fp16 mixed precision")
    ap.add_argument("--subset", type=int, default=None)
    ap.add_argument("--no-latency", action="store_true")
    ap.add_argument("--force", action="store_true", help="re-run even if metrics.json exists")
    ap.add_argument("--no-save-model", action="store_true",
                    help="do not write finetuned.pt (metrics.json only; saves disk)")
    args = ap.parse_args()

    if not args.force and os.path.exists(os.path.join(args.out, "metrics.json")):
        print(f"{args.out}/metrics.json exists -> skipping", flush=True)
        return

    ck = torch.load(args.ckpt, map_location="cpu")
    split_seed = ck.get("dense_seed", ck.get("seed"))
    set_seed(split_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(args.amp) and device.type == "cuda"
    train, val, test = get_vit_loaders(ck["dataset"], args.data, split_seed, args.batch_size,
                                       num_workers=args.workers, subset=args.subset,
                                       source=ck.get("source", "hf"))
    model = build_vit(ck).to(device)
    cal_iter = None
    if args.cal_from_val:
        cal_loader = torch.utils.data.DataLoader(
            val.dataset, batch_size=args.cal_batch, shuffle=True, drop_last=True,
            generator=torch.Generator().manual_seed(split_seed + 2000), num_workers=min(args.workers, 2))

        def cal_batches():
            while True:
                for b in cal_loader:
                    yield b
        cal_iter = cal_batches()
        print(f"SB-ECE computed on the validation images ({len(val.dataset)}); "
              f"cross-entropy on {len(train.dataset)} images", flush=True)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr_lo, momentum=0.9, weight_decay=args.wd)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    total, step = args.epochs * len(train), 0
    sb_kw = dict(n_bins=args.sb_bins, temperature=args.sb_temp, p=args.sb_p)
    for ep in range(args.epochs + args.extra_epochs):
        model.train()
        for x, y in train:
            lr = triangle_lr(step, total, args.lr_lo, args.lr_hi) if step < total else args.lr_lo
            for g in opt.param_groups:
                g["lr"] = lr
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with amp_ctx(use_amp):
                logits = model(x)
            logits = logits.float()
            loss = F.cross_entropy(logits, y)
            if args.beta_rec > 0 and cal_iter is None:
                loss = loss + args.beta_rec * sb_ece(logits, y, **sb_kw)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if args.beta_rec > 0 and cal_iter is not None:
                # separate backward pass for the calibration batch: same total gradient as one
                # combined loss, but the two graphs are never in GPU memory at the same time
                del logits, loss
                xc, yc = next(cal_iter)
                xc, yc = xc.to(device, non_blocking=True), yc.to(device, non_blocking=True)
                with amp_ctx(use_amp):
                    lc = model(xc)
                scaler.scale(args.beta_rec * sb_ece(lc.float(), yc, **sb_kw)).backward()
                del lc
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            scaler.step(opt)
            scaler.update()
            step += 1
        print(f"epoch {ep + 1}/{args.epochs + args.extra_epochs} done", flush=True)

    os.makedirs(args.out, exist_ok=True)
    # results first: if the disk is full, the weights are lost but not the numbers
    cal_iter = None
    try:  # newer common.py also writes test_samples.npz
        metrics = full_evaluation(model, val, test, device, samples_dir=args.out)
    except TypeError:  # older common.py on the cluster: no per-image results
        metrics = full_evaluation(model, val, test, device)
    metrics.update({"source_ckpt": args.ckpt, "beta_rec": args.beta_rec,
                    "beta_sel": ck.get("beta_sel"), "target": ck.get("target"),
                    "macs": vit_count_macs(model), "dense_macs": ck.get("dense_macs"),
                    "flops_reduction": ck.get("flops_reduction"),
                    "params": sum(p.numel() for p in model.parameters()),
                    "arch": model.arch(), "args": vars(args)})
    if not args.no_latency:
        metrics["latency"] = [vit_latency(model, device, 1), vit_latency(model, device, 64)]
    save_json(metrics, os.path.join(args.out, "metrics.json"))
    print(metrics["test"], metrics["test_ts"], flush=True)

    if not args.no_save_model:
        try:
            atomic_torch_save({"state_dict": model.state_dict(), **model.arch(), "source_ckpt": args.ckpt,
                               "beta_rec": args.beta_rec, "dataset": ck["dataset"], "dense_seed": split_seed,
                               "source": ck.get("source", "hf")}, os.path.join(args.out, "finetuned.pt"))
        except Exception as e:  # e.g. disk quota exceeded
            print(f"WARNING: could not save finetuned.pt ({e}); metrics.json is saved", flush=True)
            open(os.path.join(args.out, "MODEL_NOT_SAVED"), "w").close()


if __name__ == "__main__":
    main()
