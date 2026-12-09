"""
Collect test metrics of all fine-tuned runs of one setting into a CSV, for plot_rq1.py.
Run it on the machine that holds the runs (no GPU needed); copy the CSVs to where you plot.

  python collect_rq1.py --root runs/ft/cifar10 --setting "ResNet-56 / CIFAR-10" \
      --dense "runs/dense/cifar10_resnet56_seed*_posthoc_testcv.json" --out rq1_r56_c10.csv

Run folders are recognised by name:
  gd_seed<s>/f<L>_brec0            -> GD
  ns_seed<s>/f<L>_brec0            -> NS
  ours_b<beta>_seed<s>/f<L>_*_calval -> Ours   (runs without "_calval" are ignored)
Other folders (e.g. gd_from_ce_*) are ignored.

Metrics are read, per run folder, from the first source that exists:
  posthoc_testcv.json / posthoc.json  ("raw" block)
  logits.npz                          (from dump_logits.py)
  test_samples.npz                    (conf / correct / nll per image, e.g. ImageNet)
Values are stored in % for Acc, ECE, AdaECE (fractions are converted).
"""
import argparse
import csv
import glob
import json
import os
import re

import numpy as np

BINS = 15
EPS = 1e-12
PATTERNS = [
    ("GD", re.compile(r"^gd_seed(\d+)$"), re.compile(r"^f(\d+)_brec0$")),
    ("NS", re.compile(r"^ns_seed(\d+)$"), re.compile(r"^f(\d+)_brec0$")),
    ("Ours", re.compile(r"^ours_b[\d.]+_seed(\d+)$"), re.compile(r"^f(\d+)_.*_calval$")),
]


def ece_w(conf, correct):
    edges = np.linspace(0, 1, BINS + 1)
    idx = np.clip(np.searchsorted(edges, conf, side="left") - 1, 0, BINS - 1)
    return sum((idx == b).mean() * abs(correct[idx == b].mean() - conf[idx == b].mean())
               for b in range(BINS) if (idx == b).any())


def ece_m(conf, correct):
    order = np.argsort(conf, kind="stable")
    return sum(len(p) / len(conf) * abs(correct[p].mean() - conf[p].mean())
               for p in np.array_split(order, BINS) if len(p))


def from_samples(conf, correct, nll):
    return dict(acc=100 * correct.mean(), nll=float(nll.mean()),
                ece=100 * ece_w(conf, correct), adaece=100 * ece_m(conf, correct))


def read_metrics(folder):
    for name in ("posthoc_testcv.json", "posthoc.json"):
        p = os.path.join(folder, name)
        if os.path.exists(p):
            return normalise(json.load(open(p))["raw"])
    p = os.path.join(folder, "logits.npz")
    if os.path.exists(p):
        d = np.load(p)
        z = d["logits"].astype(np.float64)
        y = d["labels"].astype(np.int64)
        z -= z.max(1, keepdims=True)
        pr = np.exp(z)
        pr /= pr.sum(1, keepdims=True)
        conf = pr.max(1)
        correct = (pr.argmax(1) == y).astype(np.float64)
        nll = -np.log(np.clip(pr[np.arange(len(y)), y], EPS, None))
        return from_samples(conf, correct, nll)
    p = os.path.join(folder, "test_samples.npz")
    if os.path.exists(p):
        d = np.load(p)
        return from_samples(d["conf"].astype(np.float64), d["correct"].astype(np.float64),
                            d["nll"].astype(np.float64))
    return None


def normalise(m):
    """json from posthoc_eval.py; convert fractions to % where needed."""
    out = {}
    for k in ("acc", "nll", "ece", "adaece"):
        v = float(m[k])
        if k != "nll" and v <= 1.0:
            v *= 100
        out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder with the run folders, e.g. runs/ft/cifar10")
    ap.add_argument("--setting", required=True, help='label, e.g. "ResNet-56 / CIFAR-10"')
    ap.add_argument("--dense", default=None, help="glob of dense posthoc json files (one per seed)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = []
    for run_dir in sorted(glob.glob(os.path.join(args.root, "*"))):
        run = os.path.basename(run_dir)
        for method, run_re, lvl_re in PATTERNS:
            m = run_re.match(run)
            if not m:
                continue
            seed = int(m.group(1))
            for lvl_dir in sorted(glob.glob(os.path.join(run_dir, "*"))):
                lm = lvl_re.match(os.path.basename(lvl_dir))
                if not lm:
                    continue
                met = read_metrics(lvl_dir)
                if met is None:
                    print(f"  no metrics in {lvl_dir} -> skipped")
                    continue
                rows.append(dict(setting=args.setting, method=method, flop=int(lm.group(1)),
                                 seed=seed, **met))
    if args.dense:
        for i, p in enumerate(sorted(glob.glob(args.dense))):
            rows.append(dict(setting=args.setting, method="Dense", flop=0, seed=i,
                             **normalise(json.load(open(p))["raw"])))

    if not rows:
        raise SystemExit("no runs found - check --root and the folder names")
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["setting", "method", "flop", "seed", "acc", "nll", "ece", "adaece"])
        w.writeheader()
        w.writerows(rows)
    # short overview, to check against the paper tables
    print(f"{args.out}: {len(rows)} runs")
    for meth in ["Dense", "NS", "GD", "Ours"]:
        for fl in sorted({r["flop"] for r in rows if r["method"] == meth}):
            sel = [r for r in rows if r["method"] == meth and r["flop"] == fl]
            print(f"  {meth:5s} {fl:3d}%  n={len(sel)}  acc {np.mean([r['acc'] for r in sel]):6.2f}"
                  f"  ece {np.mean([r['ece'] for r in sel]):6.2f}")


if __name__ == "__main__":
    main()
