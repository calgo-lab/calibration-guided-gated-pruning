"""
Recovery fine-tuning of a pruned ResNet-50 on ImageNet, identical for GD, ours and NS;
then the full evaluation (r50_eval.py).

  L_rec = CE + beta_rec * SB-ECE
  --epochs passes with the GD 1-cycle LR 1e-3 -> 1e-2 -> 1e-3, then --extra-epochs at 1e-3
  (default 8 + 2 = 10 epochs on the full train set minus the val split) [ImageNet: shortened];
  SGD momentum 0.9, weight decay 1e-4, batch 128, fp16 autocast; the FINAL epoch is kept.

  python r50_finetune.py --ckpt runs/prune/imagenet/gd_seed0/pruned_flops50.pt --data ./data/imagenet256 \
      --out runs/ft/imagenet/gd_seed0/f50_brec0
"""
import argparse
import os
import time

import torch
import torch.nn.functional as F

from common import sb_ece, triangle_lr, set_seed
from r50 import NumpyLoader, get_imagenet_loaders, build_r50, save_model
from r50_eval import evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default="./data/imagenet256")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0, help="data-order seed")
    ap.add_argument("--beta-rec", type=float, default=0.0)
    ap.add_argument("--sb-bins", type=int, default=15)
    ap.add_argument("--sb-temp", type=float, default=0.01)
    ap.add_argument("--sb-p", type=int, default=2)
    ap.add_argument("--cal-from-val", action="store_true",
                    help="SB-ECE term on batches of the held-out val split (10 img/class) instead of the "
                         "training batch; val-based TS / selection are then not independent")
    ap.add_argument("--cal-batch", type=int, default=128)
    ap.add_argument("--cal-workers", type=int, default=None,
                    help="decoding workers of the calibration loader (default: same as --workers; "
                         "too few workers leave the GPU idle)")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--extra-epochs", type=int, default=2)
    ap.add_argument("--lr-lo", type=float, default=1e-3)
    ap.add_argument("--lr-hi", type=float, default=1e-2)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--val-per-class", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=8, help="0 if /dev/shm is too small")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-latency", action="store_true")
    ap.add_argument("--no-save-model", action="store_true", help="metrics only (saves disk)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if not args.force and os.path.exists(os.path.join(args.out, "metrics.json")):
        print(f"{args.out}/metrics.json exists -> skipping", flush=True)
        return
    ck = torch.load(args.ckpt, map_location="cpu")
    split_seed = ck.get("split_seed", 0)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    L = get_imagenet_loaders(args.data, split_seed, args.seed, args.batch_size, args.workers,
                             args.val_per_class, 0.1, args.smoke)
    model = build_r50(ck).to(device)
    sb_kw = dict(n_bins=args.sb_bins, temperature=args.sb_temp, p=args.sb_p)
    cal_iter = None
    if args.cal_from_val:
        cal_loader = NumpyLoader(L["val"].dataset, batch_size=args.cal_batch, shuffle=True, drop_last=True,
                                 generator=torch.Generator().manual_seed(split_seed + 2000),
                                 num_workers=args.cal_workers if args.cal_workers is not None else args.workers,
                                 persistent_workers=(args.cal_workers if args.cal_workers is not None else args.workers) > 0)

        def cal_batches():
            while True:
                for b in cal_loader:
                    yield b
        cal_iter = cal_batches()
        print(f"SB-ECE computed on the val split ({len(L['val'].dataset)} images)", flush=True)

    opt = torch.optim.SGD(model.parameters(), lr=args.lr_lo, momentum=0.9, weight_decay=args.wd)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    loader = L["train"]
    total, step, t0 = args.epochs * len(loader), 0, time.time()
    for epoch in range(args.epochs + args.extra_epochs):
        model.train()
        for x, y in loader:
            lr = triangle_lr(step, total, args.lr_lo, args.lr_hi) if step < total else args.lr_lo
            for gr in opt.param_groups:
                gr["lr"] = lr
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            if args.beta_rec > 0:
                if cal_iter is not None:
                    xc, yc = next(cal_iter)
                    xc, yc = xc.to(device, non_blocking=True), yc.to(device, non_blocking=True)
                    loss = loss + args.beta_rec * sb_ece(model(xc), yc, **sb_kw)
                else:
                    loss = loss + args.beta_rec * sb_ece(logits, y, **sb_kw)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            step += 1
            if step % 1000 == 0:
                print(f"  step {step} | loss {loss.item():.3f} | lr {lr:.4f} | "
                      f"{(time.time() - t0) / 60:.1f} min", flush=True)
        print(f"epoch {epoch + 1}/{args.epochs + args.extra_epochs} done | "
              f"{(time.time() - t0) / 60:.1f} min", flush=True)

    m = evaluate(model, L, device, args.out, latency=not args.no_latency, extra={
        "source_ckpt": args.ckpt, "beta_rec": args.beta_rec, "beta_sel": ck.get("beta_sel"),
        "method": ck.get("method", "gd" if ck.get("beta_sel", 0) == 0 else "ours"),
        "target": ck.get("target"), "flops_reduction": ck.get("flops_reduction"),
        "dense_macs": ck.get("dense_macs"), "args": vars(args)})
    print(f"test top-1 {m['test']['acc']:.2f} | ECE {m['test']['ece']:.2f} | AdaECE "
          f"{m['test']['adaece']:.2f} | NLL {m['test']['nll']:.3f} | TS-ECE {m['test_ts']['ece']:.2f}",
          flush=True)
    if not args.no_save_model:
        try:
            save_model(model.cpu(), os.path.join(args.out, "finetuned.pt"),
                       {"source_ckpt": args.ckpt, "beta_rec": args.beta_rec, "split_seed": split_seed})
        except Exception as e:  # e.g. disk full: results are already saved
            print(f"WARNING: could not save finetuned.pt ({e}); metrics.json is saved", flush=True)
            open(os.path.join(args.out, "MODEL_NOT_SAVED"), "w").close()


if __name__ == "__main__":
    main()
    # exit hard: everything is saved; avoids the process hanging on data-worker shutdown
    import sys
    sys.stdout.flush()
    os._exit(0)
