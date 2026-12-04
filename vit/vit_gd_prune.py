"""
Gate Decorator Tick-Tock pruning for ViTs (ViT-B/16 by default), same procedure as
gd_prune.py for WRN.

  beta_sel = 0 -> baseline GD ; beta_sel > 0 -> our method (CE + beta_sel * SB-ECE)

Tick : 1 epoch; all Linear/Conv weights frozen except the classifier head; gates
       (LayerNorm weights, MLP gates), LN biases, tokens trained (LR 1e-3);
       Taylor scores sum_batches |phi * dL/dphi| (from UNSCALED fp16 gradients;
       batches with overflowing gradients are skipped); physically remove the
       lowest-score units globally: --prune-frac of the remaining (1%), >= 10% per layer
Tock : after every 10 ticks; 10 epochs; L + lambda * sum|phi|; LR 1e-3 -> 1e-2 -> 1e-3;
       SGD momentum 0.9; grad clip 1.0
Targets: FLOP reductions. Attention matmuls, attn.proj and the patch embedding are
not pruned: max reachable reduction ~81% for ViT-B/16 (~71% for DeiT-Tiny).

Example:
  for s in 0 1 2; do
    python vit_gd_prune.py --dense runs/vit_dense/cifar10_vit-base_seed$s.pt --out runs/vit_prune/cifar10/gd_seed$s
  done
"""
import argparse
import copy
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (sb_ece, triangle_lr, set_seed, collect_logits, calibration_metrics, save_json,
                    atomic_torch_save, load_json_or_empty)
from vit import (build_vit, decorate_vit, undecorate_vit, vit_units, vit_gates, vit_unit_size,
                 vit_prune_unit, vit_count_macs, vit_unit_costs, get_vit_loaders, amp_ctx)


def task_loss(logits, y, beta, sb_kw):
    logits = logits.float()
    loss = F.cross_entropy(logits, y)
    if beta > 0:
        loss = loss + beta * sb_ece(logits, y, **sb_kw)
    return loss


def run_tick(model, loader, device, args, sb_kw, use_amp):
    model.train()
    frozen = []
    for m in model.modules():
        if isinstance(m, (nn.Linear, nn.Conv2d)) and m is not model.head:
            for p in m.parameters():
                p.requires_grad_(False)
                frozen.append(p)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=args.tick_lr, momentum=0.9, weight_decay=args.wd)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    gs = vit_gates(model)
    scores = [torch.zeros_like(g) for g in gs]
    skipped = 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with amp_ctx(use_amp):
            logits = model(x)
        loss = task_loss(logits, y, args.beta_sel, sb_kw)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        with torch.no_grad():
            if all(torch.isfinite(g.grad).all() for g in gs):
                for s, g in zip(scores, gs):
                    s += (g.grad * g).abs()
            else:
                skipped += 1
        torch.nn.utils.clip_grad_norm_(params, args.clip)
        scaler.step(opt)
        scaler.update()
    for p in frozen:
        p.requires_grad_(True)
    if skipped:
        print(f"  (tick: {skipped} batches with non-finite fp16 gradients skipped)", flush=True)
    return [s.cpu() for s in scores]


def run_tock(model, loader, device, args, sb_kw, use_amp):
    model.train()
    for p in model.parameters():
        p.requires_grad_(True)
    opt = torch.optim.SGD(model.parameters(), lr=args.tock_lr_lo, momentum=0.9, weight_decay=args.wd)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    total, step = args.tock_epochs * len(loader), 0
    for _ in range(args.tock_epochs):
        for x, y in loader:
            for g in opt.param_groups:
                g["lr"] = triangle_lr(step, total, args.tock_lr_lo, args.tock_lr_hi)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with amp_ctx(use_amp):
                logits = model(x)
            loss = task_loss(logits, y, args.beta_sel, sb_kw)
            loss = loss + args.lam * sum(g.float().abs().sum() for g in vit_gates(model))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            scaler.step(opt)
            scaler.update()
            step += 1


def select(scores, costs, sizes, min_ch, n_max, cur, stop):
    cand = sorted((v, u, c) for u, s in enumerate(scores) for c, v in enumerate(s.tolist()))
    removed, left, macs, n = [set() for _ in scores], list(sizes), cur, 0
    for v, u, c in cand:
        if n >= n_max or macs <= stop:
            break
        if left[u] <= min_ch[u]:
            continue
        removed[u].add(c)
        left[u] -= 1
        macs -= costs[u]
        n += 1
    return removed, n


def auto_resume(args):
    """Find this run's pruned_flopsXX.pt files in --out.
    Returns (all_targets_done, latest_valid_checkpoint_or_None)."""
    import glob
    found = []
    for p in glob.glob(os.path.join(args.out, "pruned_flops*.pt")):
        try:
            c = torch.load(p, map_location="cpu")
        except Exception as e:  # e.g. written while the disk was full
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
    ap.add_argument("--dense", required=True)
    ap.add_argument("--data", default="./data", help="ViT-only data folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--beta-sel", type=float, default=0.0)
    ap.add_argument("--sb-bins", type=int, default=15)
    ap.add_argument("--sb-temp", type=float, default=0.01)
    ap.add_argument("--sb-p", type=int, default=2)
    ap.add_argument("--lam", type=float, default=1e-3)
    ap.add_argument("--prune-frac", type=float, default=0.01)
    ap.add_argument("--ticks-per-tock", type=int, default=10)
    ap.add_argument("--tock-epochs", type=int, default=10)
    ap.add_argument("--tick-lr", type=float, default=1e-3)
    ap.add_argument("--tock-lr-lo", type=float, default=1e-3)
    ap.add_argument("--tock-lr-hi", type=float, default=1e-2)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--min-ratio", type=float, default=0.1)
    ap.add_argument("--no-initial-tock", action="store_true")
    ap.add_argument("--targets", type=float, nargs="+", default=[0.1, 0.3, 0.5, 0.7, 0.8])
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=2, help="use 0 if /dev/shm is too small")
    ap.add_argument("--amp", type=int, default=1, help="1: fp16 mixed precision")
    ap.add_argument("--subset", type=int, default=None)
    ap.add_argument("--resume", default=None, help="continue from a pruned_flopsXX.pt of THIS run")
    ap.add_argument("--no-auto-resume", action="store_true",
                    help="by default a finished run is skipped and an interrupted one resumed")
    args = ap.parse_args()

    if not args.resume and not args.no_auto_resume:
        done, latest = auto_resume(args)
        if done:
            print(f"all targets already saved in {args.out} -> skipping", flush=True)
            return
        if latest:
            args.resume = latest

    ck = torch.load(args.dense, map_location="cpu")
    seed = ck["seed"] if args.seed is None else args.seed
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(args.amp) and device.type == "cuda"
    dataset, source = ck["dataset"], ck.get("source", "hf")
    train, val, _ = get_vit_loaders(dataset, args.data, ck["seed"], args.batch_size,
                                    num_workers=args.workers, subset=args.subset, source=source)
    dense_model = decorate_vit(build_vit(ck))
    units = vit_units(dense_model)
    sizes0 = [vit_unit_size(dense_model, u) for u in units]
    if args.resume:
        rk = torch.load(args.resume, map_location="cpu")
        if rk.get("beta_sel") != args.beta_sel or rk.get("dense") != args.dense:
            raise ValueError("--resume checkpoint comes from a different run (beta_sel / dense differ)")
        model = decorate_vit(build_vit(rk)).to(device)
        del dense_model
    else:
        model = dense_model.to(device)
    sb_kw = dict(n_bins=args.sb_bins, temperature=args.sb_temp, p=args.sb_p)
    os.makedirs(args.out, exist_ok=True)
    save_json({**vars(args), "dense_seed": ck["seed"], "data_seed": seed, "dataset": dataset},
              os.path.join(args.out, "config.json"))

    min_ch = [max(1, int(s * args.min_ratio)) for s in sizes0]
    t0 = time.time()
    if args.resume:
        dense, orig_idx, tick = rk["dense_macs"], rk["orig_idx"], rk["tick"]
        pending = [t for t in sorted(args.targets) if t > rk["flops_reduction"] + 1e-9]
        log = [e for e in load_json_or_empty(os.path.join(args.out, "log.json"))
               if isinstance(e, dict) and e.get("tick", 0) <= tick]
        print(f"resuming from {args.resume}: tick {tick}, FLOPs -{100 * rk['flops_reduction']:.2f}%, "
              f"remaining targets {pending}", flush=True)
    else:
        dense = vit_count_macs(model)
        orig_idx = [list(range(s)) for s in sizes0]
        pending, log, tick = sorted(args.targets), [], 0
    print(f"{dataset} {model.cfg.get('name', 'vit')} | dense MACs {dense / 1e9:.3f}G | "
          f"{len(units)} gated units, {sum(sizes0)} channels | beta_sel={args.beta_sel} | "
          f"fp16={use_amp}", flush=True)
    if args.resume:
        if pending and tick % args.ticks_per_tock == 0:
            print("tock (was due right after the resumed checkpoint)", flush=True)
            run_tock(model, train, device, args, sb_kw, use_amp)
    elif not args.no_initial_tock:
        print("initial tock", flush=True)
        run_tock(model, train, device, args, sb_kw, use_amp)

    while pending:
        scores = run_tick(model, train, device, args, sb_kw, use_amp)
        sizes = [vit_unit_size(model, u) for u in units]
        removed, n = select(scores, vit_unit_costs(model, units), sizes, min_ch,
                            max(1, int(sum(sizes) * args.prune_frac)),
                            vit_count_macs(model), dense * (1 - pending[0]))
        if n == 0:
            print("nothing left to prune (min-ratio reached everywhere); unreachable targets:", pending)
            break
        for u, unit in enumerate(units):
            if removed[u]:
                keep = [c for c in range(sizes[u]) if c not in removed[u]]
                vit_prune_unit(model, unit, keep)
                orig_idx[u] = [orig_idx[u][c] for c in keep]
        tick += 1
        macs = vit_count_macs(model)
        red = 1 - macs / dense
        lv, yv = collect_logits(model, val, device)
        m = calibration_metrics(lv, yv)
        log.append({"tick": tick, "removed": n, "macs": macs, "flops_reduction": red, "val": m,
                    "sizes": [vit_unit_size(model, u) for u in units],
                    "minutes": (time.time() - t0) / 60})
        print(f"tick {tick:4d} | FLOPs -{100 * red:5.2f}% | val acc {m['acc']:.2f} "
              f"ece {m['ece']:.2f} | {log[-1]['minutes']:.1f} min", flush=True)
        while pending and red >= pending[0] - 1e-9:
            t = pending.pop(0)
            path = os.path.join(args.out, f"pruned_flops{int(round(100 * t)):02d}.pt")
            plain = undecorate_vit(copy.deepcopy(model)).cpu()
            atomic_torch_save({"state_dict": plain.state_dict(), **plain.arch(), "target": t,
                        "flops_reduction": red, "macs": macs, "dense_macs": dense, "tick": tick,
                        "units": units, "orig_idx": orig_idx, "beta_sel": args.beta_sel,
                        "dense": args.dense, "dataset": dataset, "dense_seed": ck["seed"],
                        "data_seed": seed, "source": source}, path)
            print(f"  saved {path}", flush=True)
        if pending and tick % args.ticks_per_tock == 0:
            run_tock(model, train, device, args, sb_kw, use_amp)
        save_json(log, os.path.join(args.out, "log.json"))
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
