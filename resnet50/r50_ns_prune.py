"""
Network Slimming (Liu et al., ICCV 2017) on ResNet-50 / ImageNet, same units and FLOP
targets as Gate Decorator:

  1. sparsity training from the shared dense model: CE + s * sum|gamma| over bn1 and bn2
     of every bottleneck (the prunable layers), --sr-epochs over the FULL train set
     [ImageNet: short, from a pretrained model; NS normally trains sparsity from scratch]
  2. one global |gamma| ranking; for each FLOP target the smallest number of channels is
     removed that reaches it (binary search), keeping >= 10% of every layer
  3. saves physically smaller models + retained original channel indices; fine-tuning is
     the identical r50_finetune.py

  python r50_ns_prune.py --dense runs/dense/imagenet_r50.pt --data ./data/imagenet256 \
      --out runs/prune/imagenet/ns_seed0 --targets 0.3 0.5
"""
import argparse
import copy
import os
import time

import torch
import torch.nn.functional as F

from common import (triangle_lr, set_seed, collect_logits, calibration_metrics, save_json,
                    atomic_torch_save, load_json_or_empty)
from r50 import (get_imagenet_loaders, build_r50, r50_units, unit_bn, prune_unit, r50_macs,
                 save_model)


def sparsity_training(model, loader, device, args):
    model.train()
    bns = [unit_bn(model, u) for u in r50_units(model)]
    opt = torch.optim.SGD(model.parameters(), lr=args.lr_lo, momentum=0.9, weight_decay=args.wd)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    total, step, t0 = args.sr_epochs * len(loader), 0, time.time()
    for epoch in range(args.sr_epochs):
        for x, y in loader:
            for gr in opt.param_groups:
                gr["lr"] = triangle_lr(step, total, args.lr_lo, args.lr_hi)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            loss = F.cross_entropy(model(x), y) + args.s * sum(b.weight.abs().sum() for b in bns)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            step += 1
            if step % 500 == 0:
                print(f"  sparsity step {step}/{total} | loss {loss.item():.3f} | "
                      f"{(time.time() - t0) / 60:.1f} min", flush=True)
        print(f"sparsity epoch {epoch + 1}/{args.sr_epochs}", flush=True)


def ranked_candidates(model, units):
    cand = []
    for u, unit in enumerate(units):
        for c, v in enumerate(unit_bn(model, unit).weight.detach().abs().cpu().tolist()):
            cand.append((v, u, c))
    return sorted(cand)


def prune_k(model, units, cand, k, min_ch):
    """Remove the k lowest-|gamma| channels (skipping layers at their floor)."""
    sizes = [unit_bn(model, u).num_features for u in units]
    removed, left, n = [set() for _ in units], list(sizes), 0
    for v, u, c in cand:
        if n >= k:
            break
        if left[u] <= min_ch[u]:
            continue
        removed[u].add(c)
        left[u] -= 1
        n += 1
    pruned = copy.deepcopy(model)
    kept = []
    for u, unit in enumerate(units):
        keep = [c for c in range(sizes[u]) if c not in removed[u]]
        kept.append(keep)
        if removed[u]:
            prune_unit(pruned, unit, keep)
    return pruned, kept, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense", required=True)
    ap.add_argument("--data", default="./data/imagenet256")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0, help="data-order seed")
    ap.add_argument("--s", type=float, default=1e-5, help="L1 weight on BN gamma")
    ap.add_argument("--sr-epochs", type=int, default=1, help="sparsity-training epochs (full train)")
    ap.add_argument("--lr-lo", type=float, default=1e-3)
    ap.add_argument("--lr-hi", type=float, default=1e-2)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--min-ratio", type=float, default=0.1)
    ap.add_argument("--targets", type=float, nargs="+", default=[0.3, 0.5])
    ap.add_argument("--val-per-class", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=8, help="0 if /dev/shm is too small")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    todo = [t for t in sorted(args.targets)
            if not os.path.exists(os.path.join(args.out, f"pruned_flops{int(round(100 * t)):02d}.pt"))]
    if not todo:
        print(f"all targets already saved in {args.out} -> skipping", flush=True)
        return
    ck = torch.load(args.dense, map_location="cpu")
    split_seed = ck.get("split_seed", 0)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    L = get_imagenet_loaders(args.data, split_seed, args.seed, args.batch_size, args.workers,
                             args.val_per_class, 0.1, args.smoke)
    model = build_r50(ck).to(device)
    os.makedirs(args.out, exist_ok=True)
    save_json({**vars(args), "split_seed": split_seed}, os.path.join(args.out, "config.json"))
    dense_macs = r50_macs(model)
    t0 = time.time()

    sparse_path = os.path.join(args.out, "sparse.pt")
    loaded = False
    if os.path.exists(sparse_path):
        try:
            model = build_r50(torch.load(sparse_path, map_location="cpu")).to(device)
            loaded = True
            print(f"reusing {sparse_path} (sparsity training already done)", flush=True)
        except Exception as e:
            print(f"ignoring unreadable {sparse_path}: {e}", flush=True)
    if not loaded:
        sparsity_training(model, L["train"], device, args)
        save_model(model, sparse_path, {"dense": args.dense, "s": args.s, "split_seed": split_seed})
    model.eval()

    units = r50_units(model)
    sizes0 = [unit_bn(model, u).num_features for u in units]
    min_ch = [max(1, int(s * args.min_ratio)) for s in sizes0]
    cand = ranked_candidates(model, units)
    log_path = os.path.join(args.out, "log.json")
    log = [e for e in load_json_or_empty(log_path) if isinstance(e, dict)]
    for t in todo:
        lo, hi, best = 0, len(cand), None
        while lo <= hi:  # smallest k whose FLOP reduction >= t
            mid = (lo + hi) // 2
            pruned, kept, n = prune_k(model, units, cand, mid, min_ch)
            red = 1 - r50_macs(pruned) / dense_macs
            if red >= t:
                best, hi = (pruned, kept, n, red), mid - 1
            else:
                lo = mid + 1
        if best is None:
            print(f"target {t:.2f} not reachable with min-ratio {args.min_ratio}")
            continue
        pruned, kept, n, red = best
        lv, yv = collect_logits(pruned, L["val"], device)
        m = calibration_metrics(lv, yv)
        path = os.path.join(args.out, f"pruned_flops{int(round(100 * t)):02d}.pt")
        macs = r50_macs(pruned)
        save_model(pruned.cpu(), path, {
            "target": t, "flops_reduction": red, "macs": macs, "dense_macs": dense_macs,
            "units": units, "orig_idx": kept, "removed_channels": n, "method": "ns", "s": args.s,
            "dense": args.dense, "dataset": "imagenet", "split_seed": split_seed})
        log.append({"target": t, "flops_reduction": red, "removed": n, "val_before_ft": m})
        save_json(log, log_path)
        print(f"target {t:.2f}: removed {n} channels, FLOPs -{100 * red:.2f}% | "
              f"val acc before fine-tuning {m['acc']:.2f} -> {path}", flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
