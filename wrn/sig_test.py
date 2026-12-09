"""
Paired bootstrap significance test between two methods (e.g. GD vs. ours) at one FLOP level,
over test images, separately for each seed, plus a pooled CI over seeds.

  python sig_test.py \
      --a runs/ft/cifar10/gd_seed{0,1,2}/f50_brec0/logits.npz \
      --b runs/ft/cifar10/ours_b0.5_seed{0,1,2}/f50_brec0.5_calval/logits.npz \
      --name-a GD --name-b Ours --bootstrap 1000 --seed 0

--a and --b must list the seeds in the same order. Positive values = method B better.
"""
import argparse

import numpy as np

BINS = 15
EPS = 1e-12


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def ece_equal_width(conf, correct, n_bins=BINS):
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.searchsorted(edges, conf, side="left") - 1, 0, n_bins - 1)
    n = len(conf)
    tot = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            tot += m.sum() / n * abs(correct[m].mean() - conf[m].mean())
    return tot


def ece_equal_mass(conf, correct, n_bins=BINS):
    order = np.argsort(conf, kind="stable")
    n = len(conf)
    tot = 0.0
    for part in np.array_split(order, n_bins):
        if len(part):
            tot += len(part) / n * abs(correct[part].mean() - conf[part].mean())
    return tot


def metrics(prob, labels, idx):
    p = prob[idx]
    y = labels[idx]
    conf = p.max(1)
    correct = (p.argmax(1) == y).astype(np.float64)
    nll = -np.log(np.clip(p[np.arange(len(y)), y], EPS, None)).mean()
    return {"ece": 100 * ece_equal_width(conf, correct),
            "adaece": 100 * ece_equal_mass(conf, correct),
            "nll": nll,
            "acc": 100 * correct.mean()}


def load(path):
    d = np.load(path)
    return softmax(d["logits"].astype(np.float64)), d["labels"].astype(np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", nargs="+", required=True, help="logits.npz of method A, one per seed")
    ap.add_argument("--b", nargs="+", required=True, help="logits.npz of method B, same seed order")
    ap.add_argument("--name-a", default="GD")
    ap.add_argument("--name-b", default="Ours")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--alpha", type=float, default=0.05)
    args = ap.parse_args()
    if len(args.a) != len(args.b):
        ap.error("--a and --b need the same number of files (one per seed)")

    keys = ["ece", "adaece", "nll", "acc"]
    # sign: positive = B better (lower ECE/AdaECE/NLL, higher accuracy)
    sign = {"ece": 1, "adaece": 1, "nll": 1, "acc": -1}
    rng = np.random.default_rng(args.seed)
    lo_q, hi_q = 100 * args.alpha / 2, 100 * (1 - args.alpha / 2)
    per_seed = []
    all_boots = []

    print(f"Paired bootstrap ({args.bootstrap} resamples), difference {args.name_a} - {args.name_b} "
          f"(accuracy: {args.name_b} - {args.name_a}); positive = {args.name_b} better\n")
    for s, (fa, fb) in enumerate(zip(args.a, args.b)):
        pa, ya = load(fa)
        pb, yb = load(fb)
        if not np.array_equal(ya, yb):
            raise SystemExit(f"seed {s}: labels differ between {fa} and {fb} (different test order?)")
        n = len(ya)
        full = np.arange(n)
        ma, mb = metrics(pa, ya, full), metrics(pb, yb, full)
        point = {k: sign[k] * (ma[k] - mb[k]) for k in keys}
        boots = {k: np.empty(args.bootstrap) for k in keys}
        for t in range(args.bootstrap):
            idx = rng.integers(0, n, n)
            ba, bb = metrics(pa, ya, idx), metrics(pb, yb, idx)
            for k in keys:
                boots[k][t] = sign[k] * (ba[k] - bb[k])
        res = {}
        print(f"seed {s}  ({n} test images)")
        for k in keys:
            lo, hi = np.percentile(boots[k], [lo_q, hi_q])
            sig = lo > 0 or hi < 0
            res[k] = (point[k], lo, hi, sig)
            print(f"  {k:7s} {ma[k]:8.3f} -> {mb[k]:8.3f}   diff {point[k]:+7.3f}  "
                  f"95% CI [{lo:+7.3f}, {hi:+7.3f}]  {'significant' if sig else '-'}")
        per_seed.append(res)
        all_boots.append(boots)
        print()

    print("Summary over seeds (significant = CI excludes 0 with the same sign in every seed)")
    for k in keys:
        diffs = np.array([r[k][0] for r in per_seed])
        all_pos = all(r[k][1] > 0 for r in per_seed)
        all_neg = all(r[k][2] < 0 for r in per_seed)
        verdict = (f"{args.name_b} significantly better" if all_pos else
                   f"{args.name_a} significantly better" if all_neg else "not significant")
        n_sig = sum(r[k][3] for r in per_seed)
        print(f"  {k:7s} mean diff {diffs.mean():+7.3f}   significant in {n_sig}/{len(per_seed)} seeds   -> {verdict}")

    print("\nPooled over seeds: mean difference and 95% CI (bootstrap replicates averaged across seeds)")
    for k in keys:
        mean_point = np.mean([r[k][0] for r in per_seed])
        pooled = np.mean([b[k] for b in all_boots], axis=0)
        lo, hi = np.percentile(pooled, [lo_q, hi_q])
        print(f"  {k:7s} {mean_point:+7.3f}  [{lo:+7.3f}, {hi:+7.3f}]  "
              f"{'significant' if (lo > 0 or hi < 0) else '-'}")


if __name__ == "__main__":
    main()