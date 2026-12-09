"""
Train the shared dense WRN once per seed. GD, Ours and NS all start from
the file this script writes, so every 0% row is the same model.

  python train_dense.py --dataset cifar10 --seed 0 --data ./data --out runs/dense
  -> runs/dense/cifar10_wrn28-10_seed0.pt  (+ _metrics.json)

Defaults follow the WRN / SB-ECE setup: 200 epochs, SGD (Nesterov, momentum 0.9),
LR 0.1 x0.2 at 60/120/160, weight decay 5e-4, batch 128, no dropout, CE loss.
The final-epoch weights are saved (no best-checkpoint selection).
"""
import argparse
import os

import torch
import torch.nn.functional as F

from common import (WideResNet, get_loaders, set_seed, full_evaluation,
                    count_macs, save_json, calibration_metrics, collect_logits)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cifar10", choices=["cifar10", "cifar100"])
    ap.add_argument("--data", default="./data")
    ap.add_argument("--download", action="store_true", help="torchvision source only")
    ap.add_argument("--source", default="hf", choices=["hf", "torchvision"],
                    help="hf = Hugging Face uoft-cs/cifar10(0); --data is the cache dir")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--depth", type=int, default=28)
    ap.add_argument("--widen", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--milestones", type=int, nargs="+", default=[60, 120, 160])
    ap.add_argument("--gamma", type=float, default=0.2)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--subset", type=int, default=None, help="smoke test: use N training images")
    ap.add_argument("--out", default="runs/dense")
    ap.add_argument("--force", action="store_true", help="re-train even if the model exists")
    args = ap.parse_args()

    tag = f"{args.dataset}_wrn{args.depth}-{args.widen}_seed{args.seed}"
    if os.path.exists(os.path.join(args.out, tag + ".pt")) and not args.force:
        print(f"{args.out}/{tag}.pt exists -> skipping", flush=True)
        return
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nc = 10 if args.dataset == "cifar10" else 100
    train_loader, val_loader, test_loader = get_loaders(
        args.dataset, args.data, args.seed, args.batch_size, num_workers=args.workers,
        subset=args.subset, download=args.download, source=args.source)

    model = WideResNet(args.depth, args.widen, nc).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9,
                          nesterov=True, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, args.milestones, args.gamma)

    os.makedirs(args.out, exist_ok=True)
    for epoch in range(args.epochs):
        model.train()
        tot, n = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            loss = F.cross_entropy(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * y.size(0)
            n += y.size(0)
        sched.step()
        if epoch % 10 == 0 or epoch == args.epochs - 1:
            lv, yv = collect_logits(model, val_loader, device)
            m = calibration_metrics(lv, yv)
            print(f"[{epoch:3d}] train loss {tot / n:.4f} | val acc {m['acc']:.2f} "
                  f"ece {m['ece']:.2f}", flush=True)

    path = os.path.join(args.out, tag + ".pt")
    torch.save({"state_dict": model.state_dict(), **model.arch(),
                "seed": args.seed, "dataset": args.dataset, "source": args.source,
                "args": vars(args)}, path)
    metrics = full_evaluation(model, val_loader, test_loader, device)
    metrics["macs"] = count_macs(model)
    save_json(metrics, os.path.join(args.out, tag + "_metrics.json"))
    print("saved", path)
    print(metrics["test"])


if __name__ == "__main__":
    main()
