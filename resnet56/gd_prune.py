"""
Gate Decorator (You et al., NeurIPS 2019) on a pre-activation WRN, following the
official code (github.com/youzhonghui/gate-decorator-pruning), with optional
SB-ECE in the loss (= our method).

  beta_sel = 0  ->  baseline Gate Decorator (cross-entropy only)
  beta_sel > 0  ->  our method (cross-entropy + beta_sel * SB-ECE)

Pipeline
  1. load the shared dense model; convert every BatchNorm to a Gated BN
     (phi := gamma, b := clamp(beta/gamma, -10, 10), gamma := 1 frozen):
       bn2 of each block -> internal channels          ('mid')
       bn1 of each block -> which residual channels feed conv1 / shortcut ('in')
       final bn1         -> which channels feed the classifier            ('fin')
     (--gate-inputs 0 gates only bn2)
  2. one tock, then repeat:
       Tick : 1 epoch; conv weights frozen, everything else trained (LR 1e-3);
              Taylor scores  Theta = sum_batches |phi * dL/dphi|;
              physically remove the lowest-score channels over ALL gated layers
              (global ranking, no normalisation): 0.2% of the remaining channels,
              keeping >= 10% of every layer
       Tock : after every 10 ticks; 10 epochs; L + 1e-3 * sum|phi|;
              LR 1e-3 -> 1e-2 -> 1e-3 (linear 1-cycle); SGD m=0.9, wd 5e-4
  3. whenever a FLOP-reduction target is reached (the last tick stops exactly on
     it), save a plain (merged-BN), physically smaller WRN plus the retained
     ORIGINAL channel indices of every layer.

Example (3 seeds):
  for s in 0 1 2; do
    python gd_prune.py --dense runs/dense/cifar10_wrn28-10_seed$s.pt --out runs/prune/cifar10/gd_seed$s
  done
"""
import argparse
import copy
import os
import time

import torch
import torch.nn.functional as F

from common import (build_wrn, decorate, undecorate, gates, prune_units, unit_size,
                    prune_unit, count_macs, unit_channel_costs, sb_ece, triangle_lr,
                    get_loaders, set_seed, collect_logits, calibration_metrics, save_json,
                    atomic_torch_save)


def task_loss(logits, y, beta, sb_kw):
    loss = F.cross_entropy(logits, y)
    if beta > 0:
        loss = loss + beta * sb_ece(logits, y, **sb_kw)
    return loss


def set_bn_eval(model):
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):  # includes GatedBN.norm
            m.eval()


# ----------------------------------------------------------------------------
# Tick: conv weights frozen, one epoch, accumulate Taylor scores of all gates
# ----------------------------------------------------------------------------
def run_tick(model, loader, device, args, sb_kw):
    model.train()
    if args.freeze_bn_tick:
        set_bn_eval(model)
    frozen = []
    for m in model.modules():
        if isinstance(m, torch.nn.Conv2d):
            for p in m.parameters():
                p.requires_grad_(False)
                frozen.append(p)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=args.tick_lr, momentum=0.9, weight_decay=args.wd)
    gate_params = gates(model)
    scores = [torch.zeros_like(g) for g in gate_params]
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        loss = task_loss(model(x), y, args.beta_sel, sb_kw)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        with torch.no_grad():
            for s, g in zip(scores, gate_params):
                s += (g.grad * g).abs()
        opt.step()
    for p in frozen:
        p.requires_grad_(True)
    return [s.cpu() for s in scores]


# ----------------------------------------------------------------------------
# Tock: full training with the gate sparsity term
# ----------------------------------------------------------------------------
def run_tock(model, loader, device, args, sb_kw):
    model.train()
    for p in model.parameters():
        p.requires_grad_(True)
    opt = torch.optim.SGD(model.parameters(), lr=args.tock_lr_lo, momentum=0.9,
                          weight_decay=args.wd)
    total, step = args.tock_epochs * len(loader), 0
    for _ in range(args.tock_epochs):
        for x, y in loader:
            for gr in opt.param_groups:
                gr["lr"] = triangle_lr(step, total, args.tock_lr_lo, args.tock_lr_hi)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            loss = task_loss(model(x), y, args.beta_sel, sb_kw)
            loss = loss + args.lam * sum(g.abs().sum() for g in gates(model))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1


# ----------------------------------------------------------------------------
# Global selection over all gated layers, stopping exactly at the next target
# ----------------------------------------------------------------------------
def select_channels(scores, costs, sizes, min_ch, n_max, cur_macs, stop_macs):
    cand = sorted((v, u, c) for u, s in enumerate(scores) for c, v in enumerate(s.tolist()))
    removed = [set() for _ in scores]
    left = list(sizes)
    macs, n = cur_macs, 0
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
        if not removed[u]:
            continue
        keep = [c for c in range(unit_size(model, unit)) if c not in removed[u]]
        prune_unit(model, unit, keep)
        orig_idx[u] = [orig_idx[u][c] for c in keep]


def gate_stats(model):
    out = []
    for g in gates(model):
        a = g.detach().abs()
        out.append({"n": a.numel(), "mean": a.mean().item(),
                    "std": a.std().item() if a.numel() > 1 else 0.0,
                    "min": a.min().item(), "max": a.max().item()})
    return out


def save_checkpoint(model, path, meta):
    plain = undecorate(copy.deepcopy(model)).cpu()
    atomic_torch_save({"state_dict": plain.state_dict(), **plain.arch(), **meta}, path)


def auto_resume(args):
    """Look for pruned_flopsXX.pt files of this run in --out.
    Returns (all_targets_done, path_of_latest_valid_checkpoint_or_None)."""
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
    ap.add_argument("--dense", required=True, help="shared dense checkpoint (train_dense.py)")
    ap.add_argument("--data", default="./data")
    ap.add_argument("--source", default=None, choices=["hf", "torchvision"],
                    help="default: same source as the dense model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=None, help="data-order seed (default: dense seed)")
    # calibration (our method); 0 = baseline Gate Decorator
    ap.add_argument("--beta-sel", type=float, default=0.0, help="SB-ECE weight in tick/tock (0 = GD)")
    ap.add_argument("--sb-bins", type=int, default=15)
    ap.add_argument("--sb-temp", type=float, default=0.01)
    ap.add_argument("--sb-p", type=int, default=2)
    # Gate Decorator (defaults = official code)
    ap.add_argument("--gate-inputs", type=int, default=1,
                    help="1: gate every BN incl. each block's bn1 and the final bn1 (official); "
                         "0: gate only the internal bn2")
    ap.add_argument("--lam", type=float, default=1e-3, help="sparsity weight on sum|phi| (official 1e-3)")
    ap.add_argument("--prune-frac", type=float, default=0.002,
                    help="fraction of the REMAINING channels removed per tick (official 0.002)")
    ap.add_argument("--ticks-per-tock", type=int, default=10)
    ap.add_argument("--tock-epochs", type=int, default=10)
    ap.add_argument("--tick-lr", type=float, default=1e-3)
    ap.add_argument("--tock-lr-lo", type=float, default=1e-3)
    ap.add_argument("--tock-lr-hi", type=float, default=1e-2)
    ap.add_argument("--wd", type=float, default=5e-4, help="official: 5e-4 on all params")
    ap.add_argument("--freeze-bn-tick", type=int, default=0,
                    help="0 (official): BN layers stay in train mode during ticks")
    ap.add_argument("--min-ratio", type=float, default=0.1,
                    help="keep >= this fraction of each layer's original channels (official 0.1)")
    ap.add_argument("--no-initial-tock", action="store_true",
                    help="skip the tock the official code runs before the first tick")
    ap.add_argument("--targets", type=float, nargs="+",
                    default=[0.1, 0.3, 0.5, 0.7, 0.9],
                    help="FLOP-reduction targets at which pruned models are saved")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--subset", type=int, default=None, help="smoke test")
    ap.add_argument("--resume", default=None,
                    help="continue from a saved pruned_flopsXX.pt of THIS run (same --out, same settings)")
    ap.add_argument("--no-auto-resume", action="store_true",
                    help="by default the script skips a finished run and resumes an interrupted one")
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
    dataset = ck["dataset"]
    source = args.source or ck.get("source", "hf")
    # same train/val split as the dense model (the split depends on the dense seed)
    train_loader, val_loader, _ = get_loaders(dataset, args.data, ck["seed"], args.batch_size,
                                              num_workers=args.workers, subset=args.subset,
                                              source=source)
    if seed != ck["seed"]:  # different data ORDER, same split (overlap control)
        g = torch.Generator().manual_seed(seed)
        train_loader = torch.utils.data.DataLoader(
            train_loader.dataset, batch_size=args.batch_size, shuffle=True, drop_last=True,
            generator=g, num_workers=args.workers, pin_memory=torch.cuda.is_available())

    dense_model = decorate(build_wrn(ck), gate_inputs=bool(args.gate_inputs))
    units = prune_units(dense_model)
    sizes0 = [unit_size(dense_model, u) for u in units]
    if args.resume:
        rk = torch.load(args.resume, map_location="cpu")
        if rk.get("beta_sel") != args.beta_sel or rk.get("dense") != args.dense:
            raise ValueError("--resume checkpoint comes from a different run (beta_sel / dense differ)")
        model = decorate(build_wrn(rk), gate_inputs=bool(args.gate_inputs)).to(device)
        if [tuple(u) for u in rk["units"]] != [tuple(u) for u in units]:
            raise ValueError("--resume checkpoint has different gated units")
        del dense_model
    else:
        model = dense_model.to(device)

    sb_kw = dict(n_bins=args.sb_bins, temperature=args.sb_temp, p=args.sb_p)
    os.makedirs(args.out, exist_ok=True)
    save_json({**vars(args), "dense_seed": ck["seed"], "data_seed": seed, "dataset": dataset,
               "units": units}, os.path.join(args.out, "config.json"))

    min_ch = [max(1, int(s * args.min_ratio)) for s in sizes0]
    t0 = time.time()
    if args.resume:
        dense_macs, orig_idx, tick = rk["dense_macs"], rk["orig_idx"], rk["tick"]
        pending = [t for t in sorted(args.targets) if t > rk["flops_reduction"] + 1e-9]
        log_path = os.path.join(args.out, "log.json")
        log = []
        if os.path.exists(log_path):
            import json
            try:
                with open(log_path) as f:
                    log = [e for e in json.load(f) if e["tick"] <= tick]
            except (json.JSONDecodeError, KeyError, TypeError):
                print(f"{log_path} is empty or damaged (e.g. disk was full) -> starting a new log",
                      flush=True)
                log = []
        print(f"resuming from {args.resume}: tick {tick}, FLOPs -{100 * rk['flops_reduction']:.2f}%, "
              f"remaining targets {pending}", flush=True)
    else:
        dense_macs = count_macs(model)
        orig_idx = [list(range(s)) for s in sizes0]
        pending = sorted(args.targets)
        log, tick = [], 0
    print(f"{dataset} | dense MACs {dense_macs / 1e9:.3f}G | {len(units)} gated layers, "
          f"{sum(sizes0)} channels | {100 * args.prune_frac:.2f}% of remaining per tick | "
          f"beta_sel={args.beta_sel}", flush=True)

    if args.resume:
        # checkpoints are saved before the tock that follows every T-th tick
        if pending and tick % args.ticks_per_tock == 0:
            print("tock (was due right after the resumed checkpoint)", flush=True)
            run_tock(model, train_loader, device, args, sb_kw)
    elif not args.no_initial_tock:
        print("initial tock", flush=True)
        run_tock(model, train_loader, device, args, sb_kw)

    while pending:
        scores = run_tick(model, train_loader, device, args, sb_kw)
        sizes = [unit_size(model, u) for u in units]
        n_per_tick = max(1, int(sum(sizes) * args.prune_frac))
        removed, n = select_channels(scores, unit_channel_costs(model, units), sizes, min_ch,
                                     n_per_tick, count_macs(model), dense_macs * (1 - pending[0]))
        if n == 0:
            print("nothing left to prune (min-ratio reached everywhere)")
            break
        apply_pruning(model, units, removed, orig_idx)
        tick += 1

        macs = count_macs(model)
        red = 1 - macs / dense_macs
        lv, yv = collect_logits(model, val_loader, device)
        m = calibration_metrics(lv, yv)
        entry = {"tick": tick, "removed": n, "macs": macs, "flops_reduction": red, "val": m,
                 "sizes": [unit_size(model, u) for u in units], "gate_stats": gate_stats(model),
                 "minutes": (time.time() - t0) / 60}
        log.append(entry)
        print(f"tick {tick:4d} | FLOPs -{100 * red:5.2f}% | val acc {m['acc']:.2f} "
              f"ece {m['ece']:.2f} | {entry['minutes']:.1f} min", flush=True)

        while pending and red >= pending[0] - 1e-9:
            t = pending.pop(0)
            path = os.path.join(args.out, f"pruned_flops{int(round(100 * t)):02d}.pt")
            save_checkpoint(model, path, {
                "target": t, "flops_reduction": red, "macs": macs, "dense_macs": dense_macs,
                "tick": tick, "units": units, "orig_idx": orig_idx, "beta_sel": args.beta_sel,
                "lam": args.lam, "dense": args.dense, "dataset": dataset,
                "dense_seed": ck["seed"], "data_seed": seed, "source": source})
            print(f"  saved {path}", flush=True)

        if pending and tick % args.ticks_per_tock == 0:
            run_tock(model, train_loader, device, args, sb_kw)
        save_json(log, os.path.join(args.out, "log.json"))

    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
