"""
Shared dense ViT per seed: fine-tune the ImageNet-pretrained ViT-B/16 (default) or
ViT-L/16 (--arch large) on CIFAR at 224x224. GD and Ours both start from this file.

  python vit_train_dense.py --arch large --dataset cifar10 --seed 0 --out runs/vitl_dense
  -> runs/vitl_dense/cifar10_vit-large_seed0.pt

  python vit_train_dense.py --dataset cifar10 --seed 0 --out runs/vit_dense
  -> runs/vit_dense/cifar10_vit-base_seed0.pt (+ _metrics.json)

Defaults: ViT-B/16, 10 epochs, SGD momentum 0.9, LR 0.01 with 1-epoch linear warm-up
then cosine, no weight decay, gradient clipping 1.0, batch 128, cross-entropy,
fp16 mixed precision. The final epoch is kept.
"""
import argparse
import math
import os

import torch
import torch.nn.functional as F

from common import set_seed, full_evaluation, save_json, collect_logits, calibration_metrics
from vit import vit_from_timm, get_vit_loaders, vit_count_macs, amp_ctx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="base", choices=["large", "base", "small", "tiny"])
    ap.add_argument("--dataset", default="cifar10", choices=["cifar10", "cifar100"])
    ap.add_argument("--data", default="./data", help="ViT-only data folder (downloaded here on first use)")
    ap.add_argument("--source", default="hf", choices=["hf", "torchvision"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=2, help="use 0 if /dev/shm is too small")
    ap.add_argument("--amp", type=int, default=1, help="1: fp16 mixed precision")
    ap.add_argument("--subset", type=int, default=None)
    ap.add_argument("--out", default="runs/vit_dense")
    ap.add_argument("--force", action="store_true", help="re-train even if the model exists")
    args = ap.parse_args()

    tag = f"{args.dataset}_vit-{args.arch}_seed{args.seed}"
    if os.path.exists(os.path.join(args.out, tag + ".pt")) and not args.force:
        print(f"{args.out}/{tag}.pt exists -> skipping", flush=True)
        return
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(args.amp) and device.type == "cuda"
    nc = 10 if args.dataset == "cifar10" else 100
    train, val, test = get_vit_loaders(args.dataset, args.data, args.seed, args.batch_size,
                                       num_workers=args.workers, subset=args.subset,
                                       source=args.source)
    model = vit_from_timm(nc, args.arch).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.wd)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    total, warm = args.epochs * len(train), int(args.warmup_epochs * len(train))
    step = 0
    for ep in range(args.epochs):
        model.train()
        tot, n = 0.0, 0
        for x, y in train:
            lr = args.lr * (step + 1) / max(warm, 1) if step < warm else \
                0.5 * args.lr * (1 + math.cos(math.pi * (step - warm) / max(total - warm, 1)))
            for g in opt.param_groups:
                g["lr"] = lr
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with amp_ctx(use_amp):
                logits = model(x)
            loss = F.cross_entropy(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * y.size(0)
            n += y.size(0)
            step += 1
        lv, yv = collect_logits(model, val, device)
        m = calibration_metrics(lv, yv)
        print(f"[{ep:2d}] train loss {tot / n:.4f} | val acc {m['acc']:.2f} ece {m['ece']:.2f}", flush=True)

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, tag + ".pt")
    torch.save({"state_dict": model.state_dict(), **model.arch(), "seed": args.seed,
                "dataset": args.dataset, "source": args.source, "arch_name": args.arch,
                "args": vars(args)}, path)
    metrics = full_evaluation(model, val, test, device)
    metrics["macs"] = vit_count_macs(model)
    save_json(metrics, os.path.join(args.out, tag + "_metrics.json"))
    print("saved", path)
    print(metrics["test"])


if __name__ == "__main__":
    main()
