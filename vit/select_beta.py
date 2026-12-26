"""
Choose beta* per FLOP level from the PRUNING LOGS (no fine-tuning, no test data).

Rule (fixed in advance; state it in the paper):
  for each level c:
    1. take the validation metrics logged after every tick, averaged over the ticks whose
       FLOP reduction is within +-window (default 2.5) percentage points of c
       (smooths the jumps caused by the tocks) -- for GD and for every beta
    2. keep the betas whose val accuracy is at most --acc-tol (default 0.5) pp below GD's
    3. among them, beta* = the one with the lowest val ECE  (--metric adaece to use AdaECE)
    4. if no beta qualifies, the level is flagged and the beta with the highest val
       accuracy is proposed (decide by hand; report it)

Run it from the project folder, e.g.
  python select_beta.py --prune-dir runs/prune/cifar10 --levels 10 30 50 70 90
  python select_beta.py --prune-dir runs/prune/cifar100 --levels 10 30 50 70 90
  python select_beta.py --prune-dir runs/vit_prune/cifar10 --levels 10 30 50 70 80
  python select_beta.py --prune-dir runs/prune/imagenet --levels 30 50 70
Writes <prune-dir>/beta_selection_seed<seed>.json and prints the fine-tuning commands for
the full method (beta_sel = beta_rec = beta*) with --ft-script.
"""
import argparse
import json
import os

KEYS = ("acc", "nll", "ece", "adaece")


def load_log(path):
    try:
        with open(path) as f:
            log = json.load(f)
        return [e for e in log if isinstance(e, dict) and "val" in e and "flops_reduction" in e]
    except Exception:
        return None


def window(log, c, w):
    xs = [e["val"] for e in log if abs(100 * e["flops_reduction"] - c) <= w]
    if not xs:
        return None
    return {k: sum(x[k] for x in xs) / len(xs) for k in KEYS} | {"n_ticks": len(xs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prune-dir", required=True, help="e.g. runs/prune/cifar10")
    ap.add_argument("--levels", type=int, nargs="+", required=True)
    ap.add_argument("--betas", nargs="+", default=["0.1", "0.5", "1.0"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--window", type=float, default=2.5, help="+- FLOP-reduction points averaged")
    ap.add_argument("--acc-tol", type=float, default=0.5, help="max val-accuracy drop vs GD (pp)")
    ap.add_argument("--metric", default="ece", choices=["ece", "adaece", "nll"])
    ap.add_argument("--ft-script", default=None,
                    help="finetune.py / vit_finetune.py / r50_finetune.py: print fine-tuning commands")
    ap.add_argument("--data", default="./data")
    args = ap.parse_args()

    gd = load_log(os.path.join(args.prune_dir, f"gd_seed{args.seed}", "log.json"))
    if not gd:
        raise SystemExit(f"no readable GD log in {args.prune_dir}/gd_seed{args.seed}")
    ours = {b: load_log(os.path.join(args.prune_dir, f"ours_b{b}_seed{args.seed}", "log.json"))
            for b in args.betas}
    missing = [b for b, l in ours.items() if not l]
    if missing:
        print(f"WARNING: no log yet for beta {missing}; they are left out\n")

    m = args.metric
    print(f"rule: val acc >= GD - {args.acc_tol} pp, then lowest val {m.upper()} "
          f"(ticks within +-{args.window} FLOP points averaged)\n")
    print(f"{'level':>5} | {'run':>9} | {'acc':>6} {'nll':>6} {'ece':>5} {'adaece':>6} | ticks | ok?")
    result = {}
    for c in args.levels:
        g = window(gd, c, args.window)
        if not g:
            print(f"{c:4d}% | GD has not reached this level")
            continue
        print(f"{c:4d}% | {'GD':>9} | {g['acc']:6.2f} {g['nll']:6.3f} {g['ece']:5.2f} {g['adaece']:6.2f} | "
              f"{g['n_ticks']:5d} |")
        cand = {}
        for b, log in ours.items():
            if not log:
                continue
            o = window(log, c, args.window)
            if not o:
                print(f"{'':5s} | {'b=' + b:>9} | not reached yet")
                continue
            ok = o["acc"] >= g["acc"] - args.acc_tol
            cand[b] = (o, ok)
            print(f"{'':5s} | {'b=' + b:>9} | {o['acc']:6.2f} {o['nll']:6.3f} {o['ece']:5.2f} "
                  f"{o['adaece']:6.2f} | {o['n_ticks']:5d} | {'yes' if ok else 'no (acc)'}")
        incomplete = len(cand) < len([b for b in ours if ours[b]]) or missing
        ok_b = {b: o for b, (o, ok) in cand.items() if ok}
        if ok_b:
            best, flag = min(ok_b, key=lambda b: ok_b[b][m]), ""
        elif cand:
            best = max(cand, key=lambda b: cand[b][0]["acc"])
            flag = f"NO beta within {args.acc_tol} pp of GD -> highest-accuracy beta proposed; decide by hand"
        else:
            continue
        if incomplete:
            flag = (flag + "; " if flag else "") + "PROVISIONAL: not all betas have reached this level"
        o = cand[best][0]
        result[str(c)] = {"beta": float(best), "val": o, "gd_val": g, "note": flag}
        print(f"{'':5s} | -> beta* = {best}  (val {m.upper()} {o[m]:.2f} vs GD {g[m]:.2f}, "
              f"acc {o['acc'] - g['acc']:+.2f} pp)" + (f"  [{flag}]" if flag else ""))
        print()

    out = os.path.join(args.prune_dir, f"beta_selection_seed{args.seed}.json")
    with open(out, "w") as f:
        json.dump({"rule": {"acc_tol_pp": args.acc_tol, "metric": m, "window": args.window,
                            "betas": args.betas, "seed": args.seed}, "levels": result}, f, indent=2)
    print(f"saved {out}")

    if args.ft_script and result:
        ds = os.path.basename(os.path.normpath(args.prune_dir))
        ft_root = os.path.join(os.path.dirname(os.path.dirname(os.path.normpath(args.prune_dir))),
                               "vitl_ft" if "vitl_prune" in args.prune_dir else
                               "vit_ft" if "vit_prune" in args.prune_dir else "ft", ds)
        print("\nfull method (beta_sel = beta_rec = beta*), one command per level:")
        for c, r in result.items():
            b = f"{r['beta']:g}" if r["beta"] != 1.0 else "1.0"
            print(f"python {args.ft_script} --ckpt {args.prune_dir}/ours_b{b}_seed{args.seed}/"
                  f"pruned_flops{int(c):02d}.pt --data {args.data} --beta-rec {b} "
                  f"--out {ft_root}/ours_b{b}_seed{args.seed}/f{c}_brec{b}")


if __name__ == "__main__":
    main()
