"""
Gate Decorator on ResNet-50 / ImageNet, with optional SB-ECE in the loss (= our method).
Same algorithm as the WRN version (gd_prune.py); ImageNet-specific choices are flagged.

  beta_sel = 0  ->  baseline Gate Decorator (cross-entropy only)
  beta_sel > 0  ->  our method (cross-entropy + beta_sel * SB-ECE in tick and tock)

  * shared dense model: torchvision ResNet-50 (r50_dense_eval.py writes it)
  * gated units: bn1 and bn2 of every bottleneck (inner channels; 32 layers, 7,552 channels)
  * Tick : one pass over the TICK SUBSET (default 10% of train) [ImageNet: subset instead of
           a full epoch]; conv weights frozen, gates / BN bias / fc trained (LR 1e-3);
           Taylor scores sum |phi * dL/dphi|; remove the lowest-scoring 1% of the remaining
           channels globally (>= 10% kept per layer); the last tick stops exactly on a target
  * Tock : before the first tick and after every 10 ticks; --tock-epochs passes over the
           subset; L + lambda * sum|phi|; LR 1e-3 -> 1e-2 -> 1e-3
  * fp16 autocast + GradScaler; Taylor scores from unscaled gradients (batches with
    non-finite gradients are skipped)
  * saves a plain (merged-BN), physically smaller ResNet-50 at every FLOP target, with the
    retained ORIGINAL channel indices; resumes automatically after an interruption

  python r50_gd_prune.py --dense runs/dense/imagenet_r50.pt --data ./data/imagenet256 \
      --out runs/prune/imagenet/gd_seed0 --beta-sel 0 --targets 0.3 0.5
"""
import argparse
import copy
import glob
import json
import os
import time

import torch
import torch.nn.functional as F

from common import (sb_ece, triangle_lr, set_seed, collect_logits, calibration_metrics,
                    save_json, load_json_or_empty)
from r50 import (get_imagenet_loaders, build_r50, decorate_r50, undecorate_r50, r50_units,
                 unit_size, r50_gates, prune_unit, r50_macs, unit_costs, save_model)


def task_loss(logits, y, beta, sb_kw):
    loss = F.cross_entropy(logits, y)
    if beta > 0:
        loss = loss + beta * sb_ece(logits, y, **sb_kw)
    return loss


def run_tick(model, loader, device, args, sb_kw):
    model.train()
    frozen = []
    for m in model.modules():
        if isinstance(m, torch.nn.Conv2d):
            for p in m.parameters():
                p.requires_grad_(False)
                frozen.append(p)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=args.tick_lr, momentum=0.9, weight_decay=args.wd)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    gs = r50_gates(model)
    scores = [torch.zeros_like(g) for g in gs]
    skipped = 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        loss = task_loss(model(x), y, args.beta_sel, sb_kw)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        with torch.no_grad():
            if all(torch.isfinite(g.grad).all() for g in gs):
                for s, g in zip(scores, gs):
                    s += (g.grad * g).abs()
            else:
                skipped += 1
        scaler.step(opt)
        scaler.update()
    for p in frozen:
        p.requires_grad_(True)
    if skipped:
        print(f"  (tick: {skipped} batches with non-finite fp16 gradients skipped)", flush=True)
    return [s.cpu() for s in scores]


def run_tock(model, loader, device, args, sb_kw):
    model.train()
    for p in model.parameters():
        p.requires_grad_(True)
    opt = torch.optim.SGD(model.parameters(), lr=args.tock_lr_lo, momentum=0.9, weight_decay=args.wd)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    total, step = args.tock_epochs * len(loader), 0
    for _ in range(args.tock_epochs):
        for x, y in loader:
            for gr in opt.param_groups:
                gr["lr"] = triangle_lr(step, total, args.tock_lr_lo, args.tock_lr_hi)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            loss = task_loss(model(x), y, args.beta_sel, sb_kw)
            loss = loss + args.lam * sum(g.abs().sum() for g in r50_gates(model))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            step += 1


def select_channels(scores, costs, sizes, min_ch, n_max, cur_macs, stop_macs):
    cand = sorted((v, u, c) for u, s in enumerate(scores) for c, v in enumerate(s.tolist()))
    removed, left, macs, n = [set() for _ in scores], list(sizes), cur_macs, 0
    for v, u, c in cand:
        if n >= n_max or macs <= stop_macs:
            break
        if left[u] <= min_ch[u]:
            continue
        removed[u].add(c)
        left[u] -= 1
        macs -= costs[u]
        n += 1
    return removed, n


def apply_pruning(model, units, removed, orig_idx):
    for u, unit in enumerate(units):
        if removed[u]:
            keep = [c for c in range(unit_size(model, unit)) if c not in removed[u]]
            prune_unit(model, unit, keep)
            orig_idx[u] = [orig_idx[u][c] for c in keep]


def auto_resume(args):
    found = []
    for p in glob.glob(os.path.join(args.out, "pruned_flops*.pt")):
        try:
            c = torch.load(p, map_location="cpu")
        except Exception as e:
            print(f"ignoring unreadable checkpoint {p}: {e}", flush=True)
            continue
        if c.get("beta_sel") != args.beta_sel or c.get("dense") != args.dense:
            raise ValueError(f"{p} belongs to a different run (beta_sel/dense differ); use another --out")
        found.append((c["tick"], c["flops_reduction"], p))
    if not found:
        return False, None
    tick, red, path = max(found)
    if all(red >= t - 1e-9 for t in args.targets):
        return True, None
    return False, path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense", required=True, help="runs/dense/imagenet_r50.pt (r50_dense_eval.py)")
    ap.add_argument("--data", default="./data/imagenet256")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0, help="data-order seed")
    ap.add_argument("--beta-sel", type=float, default=0.0, help="SB-ECE weight (0 = GD)")
    ap.add_argument("--sb-bins", type=int, default=15)
    ap.add_argument("--sb-temp", type=float, default=0.01)
    ap.add_argument("--sb-p", type=int, default=2)
    ap.add_argument("--lam", type=float, default=1e-3)
    ap.add_argument("--prune-frac", type=float, default=0.01, help="share of remaining channels per tick")
    ap.add_argument("--ticks-per-tock", type=int, default=10)
    ap.add_argument("--tock-epochs", type=int, default=1, help="passes over the tick subset per tock")
    ap.add_argument("--tick-lr", type=float, default=1e-3)
    ap.add_argument("--tock-lr-lo", type=float, default=1e-3)
    ap.add_argument("--tock-lr-hi", type=float, default=1e-2)
    ap.add_argument("--wd", type=float, default=1e-4, help="ImageNet standard")
    ap.add_argument("--min-ratio", type=float, default=0.1)
    ap.add_argument("--no-initial-tock", action="store_true")
    ap.add_argument("--targets", type=float, nargs="+", default=[0.3, 0.5])
    ap.add_argument("--tick-frac", type=float, default=0.1, help="share of train used per tick / tock")
    ap.add_argument("--val-per-class", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=8, help="0 if /dev/shm is too small")
    ap.add_argument("--smoke", action="store_true", help="tiny data subsets: quick end-to-end test")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--no-auto-resume", action="store_true")
    args = ap.parse_args()

    if not args.resume and not args.no_auto_resume:
        done, latest = auto_resume(args)
        if done:
            print(f"all targets already saved in {args.out} -> skipping", flush=True)
            return
        if latest:
            args.resume = latest

    ck = torch.load(args.dense, map_location="cpu")
    split_seed = ck.get("split_seed", 0)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    L = get_imagenet_loaders(args.data, split_seed, args.seed, args.batch_size, args.workers,
                             args.val_per_class, args.tick_frac, args.smoke)
    tick_loader, val_loader = L["tick"], L["val"]

    dense_model = decorate_r50(build_r50(ck))
    units = r50_units(dense_model)
    sizes0 = [unit_size(dense_model, u) for u in units]
    if args.resume:
        rk = torch.load(args.resume, map_location="cpu")
        if rk.get("beta_sel") != args.beta_sel or rk.get("dense") != args.dense:
            raise ValueError("--resume checkpoint comes from a different run")
        model = decorate_r50(build_r50(rk)).to(device)
        del dense_model
    else:
        model = dense_model.to(device)

    sb_kw = dict(n_bins=args.sb_bins, temperature=args.sb_temp, p=args.sb_p)
    os.makedirs(args.out, exist_ok=True)
    save_json({**vars(args), "split_seed": split_seed, "units": units,
               "n_tick_images": len(tick_loader.dataset), "n_val_images": len(val_loader.dataset)},
              os.path.join(args.out, "config.json"))
    min_ch = [max(1, int(s * args.min_ratio)) for s in sizes0]
    t0 = time.time()
    log_path = os.path.join(args.out, "log.json")
    if args.resume:
        dense_macs, orig_idx, tick = rk["dense_macs"], rk["orig_idx"], rk["tick"]
        pending = [t for t in sorted(args.targets) if t > rk["flops_reduction"] + 1e-9]
        log = [e for e in load_json_or_empty(log_path) if isinstance(e, dict) and e.get("tick", 1e9) <= tick]
        print(f"resuming from {args.resume}: tick {tick}, FLOPs -{100 * rk['flops_reduction']:.2f}%, "
              f"remaining targets {pending}", flush=True)
    else:
        dense_macs = r50_macs(model)
        orig_idx = [list(range(s)) for s in sizes0]
        pending = sorted(args.targets)
        log, tick = [], 0
    print(f"ImageNet ResNet-50 | dense MACs {dense_macs / 1e9:.3f}G | {len(units)} gated layers, "
          f"{sum(sizes0)} channels | tick subset {len(tick_loader.dataset)} images | "
          f"{100 * args.prune_frac:.1f}% per tick | beta_sel={args.beta_sel}", flush=True)

    if args.resume:
        if pending and tick % args.ticks_per_tock == 0:
            print("tock (was due right after the resumed checkpoint)", flush=True)
            run_tock(model, tick_loader, device, args, sb_kw)
    elif not args.no_initial_tock:
        print("initial tock", flush=True)
        run_tock(model, tick_loader, device, args, sb_kw)

    while pending:
        scores = run_tick(model, tick_loader, device, args, sb_kw)
        sizes = [unit_size(model, u) for u in units]
        n_per_tick = max(1, int(sum(sizes) * args.prune_frac))
        removed, n = select_channels(scores, unit_costs(model, units), sizes, min_ch, n_per_tick,
                                     r50_macs(model), dense_macs * (1 - pending[0]))
        if n == 0:
            print("nothing left to prune (min-ratio reached everywhere)")
            break
        apply_pruning(model, units, removed, orig_idx)
        tick += 1
        macs = r50_macs(model)
        red = 1 - macs / dense_macs
        lv, yv = collect_logits(model, val_loader, device)
        m = calibration_metrics(lv, yv)
        entry = {"tick": tick, "removed": n, "macs": macs, "flops_reduction": red, "val": m,
                 "sizes": [unit_size(model, u) for u in units], "minutes": (time.time() - t0) / 60}
        log.append(entry)
        print(f"tick {tick:4d} | FLOPs -{100 * red:5.2f}% | val acc {m['acc']:.2f} "
              f"ece {m['ece']:.2f} | {entry['minutes']:.1f} min", flush=True)

        while pending and red >= pending[0] - 1e-9:
            t = pending.pop(0)
            path = os.path.join(args.out, f"pruned_flops{int(round(100 * t)):02d}.pt")
            plain = undecorate_r50(copy.deepcopy(model)).cpu()
            save_model(plain, path, {
                "target": t, "flops_reduction": red, "macs": macs, "dense_macs": dense_macs,
                "tick": tick, "units": units, "orig_idx": orig_idx, "beta_sel": args.beta_sel,
                "lam": args.lam, "dense": args.dense, "dataset": "imagenet",
                "split_seed": split_seed, "data_seed": args.seed})
            print(f"  saved {path}", flush=True)

        if pending and tick % args.ticks_per_tock == 0:
            run_tock(model, tick_loader, device, args, sb_kw)
        save_json(log, log_path)

    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
