"""
beta selection on WRN from the SAVED CHECKPOINTS -- the same rule as for ViT
(vit_select_from_ckpts.py), so every setting uses one selection method.

  python resnet56_select_from_ckpts.py --prune-dir runs/prune/cifar10  --levels 10 30 50 70 90
  python resnet56_select_from_ckpts.py --prune-dir runs/prune/cifar100 --levels 10 30 50 70 90

For each level: validation acc / NLL / ECE / AdaECE of
  <prune-dir>/gd_seed0/pruned_flops<level>.pt and <prune-dir>/ours_b<beta>_seed0/...,
then: betas with val acc >= GD - 0.5 pp, beta* = lowest val ECE.
Writes / updates <prune-dir>/beta_selection_seed0.json (source: "checkpoint").
"""
import argparse
import json
import os

import torch

from common import collect_logits, calibration_metrics, set_seed
from common import build_wrn, get_loaders


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prune-dir", default="runs/prune/cifar10")
    ap.add_argument("--levels", type=int, nargs="+", default=[10, 30, 50, 70, 90])
    ap.add_argument("--betas", nargs="+", default=["0.1", "0.5", "1.0"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--acc-tol", type=float, default=0.5)
    ap.add_argument("--metric", default="ece", choices=["ece", "adaece", "nll"])
    ap.add_argument("--data", default="./data")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders = {}

    def val_metrics(path):
        ck = torch.load(path, map_location="cpu")
        key = (ck.get("dataset", "cifar10"), ck.get("dense_seed", ck.get("seed", 0)))
        if key not in loaders:
            _, val, _ = get_loaders(key[0], args.data, key[1], args.batch_size,
                                    num_workers=args.workers, source=ck.get("source", "hf"))
            loaders[key] = val
        set_seed(key[1])
        model = build_wrn(ck).to(device)
        lv, yv = collect_logits(model, loaders[key], device)
        del model
        torch.cuda.empty_cache()
        return calibration_metrics(lv, yv)

    out_path = os.path.join(args.prune_dir, f"beta_selection_seed{args.seed}.json")
    try:
        with open(out_path) as f:
            saved = json.load(f)
    except Exception:
        saved = {"levels": {}}
    m = args.metric
    print(f"rule: val acc >= GD - {args.acc_tol} pp, then lowest val {m.upper()} (saved checkpoints)\n")
    for c in args.levels:
        name = f"pruned_flops{c:02d}.pt"
        gp = os.path.join(args.prune_dir, f"gd_seed{args.seed}", name)
        if not os.path.exists(gp):
            print(f"{c:3d}%: no GD checkpoint")
            continue
        g = val_metrics(gp)
        print(f"{c:3d}% | GD      | acc {g['acc']:6.2f} nll {g['nll']:.3f} ece {g['ece']:5.2f} adaece {g['adaece']:5.2f}")
        cand = {}
        for b in args.betas:
            p = os.path.join(args.prune_dir, f"ours_b{b}_seed{args.seed}", name)
            if not os.path.exists(p):
                print(f"     | b={b:5s} | no checkpoint yet")
                continue
            o = val_metrics(p)
            ok = o["acc"] >= g["acc"] - args.acc_tol
            cand[b] = (o, ok)
            print(f"     | b={b:5s} | acc {o['acc']:6.2f} nll {o['nll']:.3f} ece {o['ece']:5.2f} "
                  f"adaece {o['adaece']:5.2f} | {'yes' if ok else 'no (acc)'}")
        ok_b = {b: o for b, (o, ok) in cand.items() if ok}
        if ok_b:
            best, note = min(ok_b, key=lambda b: ok_b[b][m]), ""
        elif cand:
            best = max(cand, key=lambda b: cand[b][0]["acc"])
            note = f"NO beta within {args.acc_tol} pp of GD -> highest-accuracy beta proposed"
        else:
            continue
        if len(cand) < len(args.betas):
            note = (note + "; " if note else "") + "PROVISIONAL: not all betas have this checkpoint"
        o = cand[best][0]
        print(f"     -> beta* = {best} (val {m.upper()} {o[m]:.2f} vs GD {g[m]:.2f}, "
              f"acc {o['acc'] - g['acc']:+.2f} pp)" + (f" [{note}]" if note else "") + "\n")
        saved.setdefault("levels", {})[str(c)] = {"beta": float(best), "val": o, "gd_val": g,
                                                   "note": note, "source": "checkpoint"}
    with open(out_path, "w") as f:
        json.dump(saved, f, indent=2)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
