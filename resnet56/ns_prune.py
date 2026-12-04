"""
Network Slimming (Liu et al., ICCV 2017) baseline in the same pipeline as GD / Ours:
same shared dense model, same data split, same FLOP counter, same physical pruning,
same FLOP targets, and afterwards the same finetune.py.

  1. sparsity training from the shared dense model: CE + s * sum|gamma| over every
     BatchNorm (each block's bn1 and bn2 and the final bn1 -- the same layers GD gates)
  2. for every FLOP-reduction target: one GLOBAL threshold on |gamma| (NS), with the
     number of removed channels found by binary search so the physically pruned
     model hits the target FLOP reduction
  3. save pruned_flops{t}.pt  ->  fine-tune with finetune.py exactly like GD / Ours

Pruning a block's bn1 channel = removing that residual channel from the block's
input (NS `select` layer); bn2 = internal channels; final bn1 = classifier inputs.

Notes for the paper:
  * NS normally trains with the sparsity term from scratch (160 epochs, LR 0.1);
    here it starts from the shared dense model so all methods share the 0% model.
  * s: NS paper uses 1e-5 for ResNet/DenseNet and 1e-4 for VGG on CIFAR.

Example (3 seeds):
  for s in 0 1 2; do
    python ns_prune.py --dense runs/dense/cifar10_wrn28-10_seed$s.pt --out runs/prune/cifar10/ns_seed$s
  done
"""
import argparse
import copy
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (build_wrn, is_resnet, prune_unit, count_macs, triangle_lr, get_loaders, set_seed,
                    collect_logits, calibration_metrics, save_json, atomic_torch_save)


def ns_units(model):
    if is_resnet(model):  # ResNet-56: inner channels only (bn1 of each block)
        return [("mid", i) for i in range(len(model.blocks()))]
    units = []
    for i, _ in enumerate(model.blocks()):
        units += [("in", i), ("mid", i)]
    units.append(("fin", None))
    return units


def ns_bn(model, unit):
    kind, i = unit
    if is_resnet(model):
        return model.blocks()[i].bn1
    if kind == "fin":
        return model.bn1
    b = model.blocks()[i]
    return b.bn1 if kind == "in" else b.bn2


def sparsity_training(model, loader, device, args):
    model.train()
    bns = [ns_bn(model, u) for u in ns_units(model)]
    opt = torch.optim.SGD(model.parameters(), lr=args.lr_lo, momentum=0.9, weight_decay=args.wd)
    total, step = args.sr_epochs * len(loader), 0
    for ep in range(args.sr_epochs):
        for x, y in loader:
            for gr in opt.param_groups:
                gr["lr"] = triangle_lr(step, total, args.lr_lo, args.lr_hi)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            loss = F.cross_entropy(model(x), y)
            loss = loss + args.s * sum(bn.weight.abs().sum() for bn in bns)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
        print(f"sparsity epoch {ep + 1}/{args.sr_epochs}", flush=True)


def ranked_candidates(model, units, min_ch):
    """All channels sorted by |gamma| (global, NS); the lowest ones are pruned first."""
    cand = []
    for u, unit in enumerate(units):
        g = ns_bn(model, unit).weight.detach().abs().cpu().tolist()
        cand += [(v, u, c) for c, v in enumerate(g)]
    cand.sort()
    return cand


@torch.no_grad()
def prune_k(model, units, cand, k, min_ch):
    """Physically prune the k lowest-|gamma| channels (respecting the per-layer floor)."""
    sizes = [ns_bn(model, u).num_features for u in units]
    removed = [set() for _ in units]
    left, n = list(sizes), 0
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
    ap.add_argument("--data", default="./data")
    ap.add_argument("--source", default=None, choices=["hf", "torchvision"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--s", type=float, default=1e-5, help="L1 weight on BN gamma (NS: 1e-5 for ResNets)")
    ap.add_argument("--sr-epochs", type=int, default=40, help="sparsity-training epochs from the dense model")
    ap.add_argument("--lr-lo", type=float, default=1e-3)
    ap.add_argument("--lr-hi", type=float, default=1e-2)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--min-ratio", type=float, default=0.1,
                    help="keep >= this fraction of each layer (same floor as GD)")
    ap.add_argument("--targets", type=float, nargs="+",
                    default=[0.1, 0.3, 0.5, 0.7, 0.9])
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--subset", type=int, default=None)
    args = ap.parse_args()

    ck = torch.load(args.dense, map_location="cpu")
    set_seed(ck["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = ck["dataset"]
    source = args.source or ck.get("source", "hf")
    train_loader, val_loader, _ = get_loaders(dataset, args.data, ck["seed"], args.batch_size,
                                              num_workers=args.workers, subset=args.subset,
                                              source=source)
    model = build_wrn(ck).to(device)
    os.makedirs(args.out, exist_ok=True)
    save_json({**vars(args), "dense_seed": ck["seed"], "dataset": dataset},
              os.path.join(args.out, "config.json"))

    dense_macs = count_macs(model)
    t0 = time.time()
    todo = [t for t in sorted(args.targets)
            if not os.path.exists(os.path.join(args.out, f"pruned_flops{int(round(100 * t)):02d}.pt"))]
    if not todo:
        print(f"all targets already saved in {args.out} -> skipping", flush=True)
        return
    sparse_path = os.path.join(args.out, "sparse.pt")
    sparse_ok = False
    if os.path.exists(sparse_path):
        try:
            sk = torch.load(sparse_path, map_location="cpu")
            model.load_state_dict(sk["state_dict"])
            sparse_ok = True
            print(f"reusing {sparse_path} (sparsity training already done)", flush=True)
        except Exception as e:
            print(f"ignoring unreadable {sparse_path}: {e}", flush=True)
    if not sparse_ok:
        sparsity_training(model, train_loader, device, args)
        atomic_torch_save({"state_dict": model.cpu().state_dict(), **model.arch(), "dataset": dataset,
                           "dense_seed": ck["seed"], "source": source}, sparse_path)
    model.to(device).eval()
    args.targets = todo

    units = ns_units(model)
    sizes0 = [ns_bn(model, u).num_features for u in units]
    min_ch = [max(1, int(s * args.min_ratio)) for s in sizes0]
    cand = ranked_candidates(model, units, min_ch)
    log_path = os.path.join(args.out, "log.json")
    log = []
    if os.path.exists(log_path):
        import json
        try:
            with open(log_path) as f:
                log = json.load(f)
        except json.JSONDecodeError:
            print(f"{log_path} is empty or damaged -> starting a new log", flush=True)
            log = []
    for t in sorted(args.targets):
        lo, hi, best = 0, len(cand), None
        while lo <= hi:  # smallest k whose FLOP reduction >= t
            mid = (lo + hi) // 2
            pruned, kept, n = prune_k(model, units, cand, mid, min_ch)
            red = 1 - count_macs(pruned) / dense_macs
            if red >= t:
                best, hi = (pruned, kept, n, red), mid - 1
            else:
                lo = mid + 1
        if best is None:
            print(f"target {t:.2f} not reachable with min-ratio {args.min_ratio}")
            continue
        pruned, kept, n, red = best
        lv, yv = collect_logits(pruned, val_loader, device)
        m = calibration_metrics(lv, yv)
        path = os.path.join(args.out, f"pruned_flops{int(round(100 * t)):02d}.pt")
        atomic_torch_save({"state_dict": pruned.cpu().state_dict(), **pruned.arch(),
                    "target": t, "flops_reduction": red, "macs": count_macs(pruned.to(device)),
                    "dense_macs": dense_macs, "units": units, "orig_idx": kept,
                    "removed_channels": n, "method": "ns", "s": args.s,
                    "dense": args.dense, "dataset": dataset, "dense_seed": ck["seed"],
                    "source": source}, path)
        log.append({"target": t, "flops_reduction": red, "removed": n, "val_before_ft": m})
        print(f"target {t:.2f}: removed {n} channels, FLOPs -{100 * red:.2f}% | "
              f"val acc before fine-tuning {m['acc']:.2f} -> {path}", flush=True)
        save_json(log, os.path.join(args.out, "log.json"))
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
