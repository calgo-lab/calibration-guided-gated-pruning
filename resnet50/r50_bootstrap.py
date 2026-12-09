"""
Paired bootstrap over the 50,000 test images (one training run per method on ImageNet).

  python r50_bootstrap.py runs/ft/imagenet/gd_seed0/f50_brec0 runs/ft/imagenet/ours_b0.5_seed0/f50_brec0

Both runs are evaluated on the SAME resampled images in every round; the 95% interval of
the difference (B - A) is what tells whether B is better than A. The intervals capture
evaluation uncertainty (which test images), not training variance (seeds) -- say so.
Writes <run_b>/bootstrap_vs_<name_a>.json.
"""
import argparse
import json
import os

import numpy as np

N_BINS = 15


def ece_eqwidth(conf, correct):
    edges = np.linspace(0, 1, N_BINS + 1)
    b = np.clip(np.searchsorted(edges, conf, side="left") - 1, 0, N_BINS - 1)  # (lo, hi] bins
    n = len(conf)
    cnt = np.bincount(b, minlength=N_BINS)
    sc = np.bincount(b, weights=conf, minlength=N_BINS)
    sa = np.bincount(b, weights=correct, minlength=N_BINS)
    m = cnt > 0
    return 100.0 * np.sum(np.abs(sa[m] - sc[m])) / n


def ece_adaptive(conf, correct):
    order = np.argsort(conf, kind="stable")
    err = 0.0
    for idx in np.array_split(order, N_BINS):
        if len(idx):
            err += len(idx) * abs(correct[idx].mean() - conf[idx].mean())
    return 100.0 * err / len(conf)


def metrics(d, idx, ts=False):
    sfx = "_ts" if ts else ""
    conf, corr, nll = d["conf" + sfx][idx], d["correct" + sfx][idx].astype(np.float64), d["nll" + sfx][idx]
    return {"acc": 100.0 * corr.mean(), "nll": float(nll.mean()),
            "ece": ece_eqwidth(conf, corr), "adaece": ece_adaptive(conf, corr)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_a")
    ap.add_argument("run_b")
    ap.add_argument("--rounds", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    A = dict(np.load(os.path.join(args.run_a, "test_samples.npz")))
    B = dict(np.load(os.path.join(args.run_b, "test_samples.npz")))
    assert np.array_equal(A["labels"], B["labels"]), "the two runs were not evaluated on the same test images"
    n = len(A["labels"])
    rng = np.random.default_rng(args.seed)
    out = {"run_a": args.run_a, "run_b": args.run_b, "rounds": args.rounds, "n": n}
    for ts in (False, True):
        point_a, point_b = metrics(A, np.arange(n), ts), metrics(B, np.arange(n), ts)
        diffs = {k: [] for k in point_a}
        for _ in range(args.rounds):
            idx = rng.integers(0, n, n)
            ma, mb = metrics(A, idx, ts), metrics(B, idx, ts)
            for k in diffs:
                diffs[k].append(mb[k] - ma[k])
        res = {}
        for k in diffs:
            lo, hi = np.percentile(diffs[k], [2.5, 97.5])
            res[k] = {"a": point_a[k], "b": point_b[k], "diff_b_minus_a": point_b[k] - point_a[k],
                      "ci95": [float(lo), float(hi)], "excludes_0": bool(lo > 0 or hi < 0)}
        out["after_temperature_scaling" if ts else "raw"] = res
        print(("after temperature scaling" if ts else "raw") + f"  (B - A, 95% CI over {args.rounds} rounds)")
        for k, r in res.items():
            print(f"  {k:7s} A {r['a']:7.3f} | B {r['b']:7.3f} | diff {r['diff_b_minus_a']:+.3f} "
                  f"[{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]" + ("  *" if r["excludes_0"] else ""))
    path = os.path.join(args.run_b, f"bootstrap_vs_{os.path.basename(os.path.normpath(args.run_a))}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n* = the interval excludes 0\nsaved {path}")


if __name__ == "__main__":
    main()
