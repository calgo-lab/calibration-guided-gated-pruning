#!/usr/bin/env python3
"""
Post-hoc recalibration (TS + IR) with 2-fold cross-fitting and bootstrap standard errors.

Intended for single-run settings (e.g. ResNet-50 / ImageNet), where "mean +- std over
seeds" is not available. For every method it reports, on the test set:

    Acc, NLL, ECE, AdaECE                (uncalibrated)
    TS-ECE, TS-AdaECE                    (temperature scaling, 2-fold cross-fitted)
    IR-ECE, IR-AdaECE                    (isotonic regression on top-label confidence, 2-fold cross-fitted)

each as   point estimate +- bootstrap standard error   (B resamples of test images).
With --ref GD it also runs a *paired* bootstrap (same resampled images for all methods)
and marks metrics where a method is significantly better than every reference method (95% CI).

Input: one .npz per method with arrays
    logits : (N, K) float   -- raw logits on the test set (ImageNet: official val set)
    labels : (N,)   int
All files must contain the same test images in the same order.

Example:
    python bootstrap_posthoc.py \
        --inputs NS=ns_30.npz GD=gd_30.npz Ours=ours_30.npz Dense=dense.npz \
        --ref GD NS --bootstrap 1000 --seed 0 --latex
"""
import argparse
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax
from sklearn.isotonic import IsotonicRegression

N_BINS = 15


# ----------------------------------------------------------------------------- metrics
def ece_equal_width(conf, correct, n_bins=N_BINS):
    """Standard ECE with equal-width bins on [0, 1]."""
    idx = np.clip((conf * n_bins).astype(int), 0, n_bins - 1)
    # bins are (m-1)/M < c <= m/M ; conf exactly on an edge goes to the lower bin
    on_edge = (conf * n_bins == idx) & (idx > 0)
    idx = idx - on_edge.astype(int)
    n = len(conf)
    cnt = np.bincount(idx, minlength=n_bins)
    s_conf = np.bincount(idx, weights=conf, minlength=n_bins)
    s_acc = np.bincount(idx, weights=correct, minlength=n_bins)
    return np.abs(s_acc - s_conf).sum() / n  # = sum_m |B_m|/N * |acc - conf|


def ece_equal_mass(conf, correct, n_bins=N_BINS):
    """AdaECE: equal-mass bins; ties broken by sample order (stable sort)."""
    order = np.argsort(conf, kind="stable")
    c, a = conf[order], correct[order]
    n = len(c)
    edges = np.linspace(0, n, n_bins + 1).round().astype(int)
    tot = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi > lo:
            tot += abs(a[lo:hi].sum() - c[lo:hi].sum())
    return tot / n


# ----------------------------------------------------------------------------- recalibration
def fit_temperature(logits, labels):
    def nll(log_t):
        lp = log_softmax(logits / np.exp(log_t), axis=1)
        return -lp[np.arange(len(labels)), labels].mean()
    res = minimize_scalar(nll, bounds=(-3.0, 3.0), method="bounded")
    return float(np.exp(res.x))


def cross_fit(logits, labels, folds):
    """Returns per-sample (conf, correct) after TS and after IR, using 2-fold cross-fitting:
    each half is recalibrated with parameters fitted on the other half."""
    probs = np.exp(log_softmax(logits, axis=1))
    pred = probs.argmax(1)
    correct = (pred == labels).astype(float)
    conf_raw = probs.max(1)

    conf_ts = np.empty_like(conf_raw)
    conf_ir = np.empty_like(conf_raw)
    temps = []
    for fit_idx, app_idx in [(folds[0], folds[1]), (folds[1], folds[0])]:
        # temperature scaling (does not change the argmax)
        t = fit_temperature(logits[fit_idx], labels[fit_idx])
        temps.append(t)
        p_t = np.exp(log_softmax(logits[app_idx] / t, axis=1))
        conf_ts[app_idx] = p_t.max(1)
        # isotonic regression on the top-label confidence (labels unchanged)
        ir = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        ir.fit(conf_raw[fit_idx], correct[fit_idx])
        conf_ir[app_idx] = ir.predict(conf_raw[app_idx])
    nll_i = -log_softmax(logits, axis=1)[np.arange(len(labels)), labels]
    return dict(correct=correct, conf_raw=conf_raw, conf_ts=conf_ts,
                conf_ir=conf_ir, nll_i=nll_i, temps=temps)


def all_metrics(d, idx):
    c = d["correct"][idx]
    return {
        "Acc":       100 * c.mean(),
        "NLL":       d["nll_i"][idx].mean(),
        "ECE":       100 * ece_equal_width(d["conf_raw"][idx], c),
        "AdaECE":    100 * ece_equal_mass(d["conf_raw"][idx], c),
        "TS-ECE":    100 * ece_equal_width(d["conf_ts"][idx], c),
        "TS-AdaECE": 100 * ece_equal_mass(d["conf_ts"][idx], c),
        "IR-ECE":    100 * ece_equal_width(d["conf_ir"][idx], c),
        "IR-AdaECE": 100 * ece_equal_mass(d["conf_ir"][idx], c),
    }


METRICS = ["Acc", "NLL", "ECE", "AdaECE", "TS-ECE", "TS-AdaECE", "IR-ECE", "IR-AdaECE"]
HIGHER_IS_BETTER = {"Acc"}


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True, help="NAME=path.npz ...")
    ap.add_argument("--ref", nargs="*", default=[], help="reference methods for the paired test, e.g. GD NS")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--latex", action="store_true")
    args = ap.parse_args()

    data = {}
    labels0 = None
    for item in args.inputs:
        name, path = item.split("=", 1)
        z = np.load(path)
        logits, labels = z["logits"].astype(np.float64), z["labels"].astype(int)
        if labels0 is None:
            labels0 = labels
        elif not np.array_equal(labels, labels0):
            raise SystemExit(f"{name}: labels differ from the first file -- test sets must be identical and in the same order")
        data[name] = logits
    n = len(labels0)
    rng = np.random.default_rng(args.seed)

    # shuffled 2-fold split (ImageNet val is sorted by class -> never split by position)
    perm = rng.permutation(n)
    folds = (np.sort(perm[: n // 2]), np.sort(perm[n // 2:]))

    per = {m: cross_fit(lg, labels0, folds) for m, lg in data.items()}
    full = {m: all_metrics(d, np.arange(n)) for m, d in per.items()}

    # paired bootstrap: same resampled images for every method
    boots = {m: {k: [] for k in METRICS} for m in per}
    for _ in range(args.bootstrap):
        idx = rng.integers(0, n, n)
        for m, d in per.items():
            for k, v in all_metrics(d, idx).items():
                boots[m][k].append(v)
    boots = {m: {k: np.asarray(v) for k, v in bm.items()} for m, bm in boots.items()}

    # significance: method better than every reference (95% CI of paired difference excludes 0)
    sig = {m: set() for m in per}
    for m in per:
        if m in args.ref or not args.ref:
            continue
        for k in METRICS:
            ok = True
            for r in args.ref:
                diff = boots[m][k] - boots[r][k]
                if k not in HIGHER_IS_BETTER:
                    diff = -diff  # positive = m better
                lo = np.percentile(diff, 2.5)
                ok &= lo > 0
            if ok:
                sig[m].add(k)

    print(f"N = {n}, bootstrap B = {args.bootstrap}, seed = {args.seed}")
    for m, d in per.items():
        print(f"  {m}: fitted temperatures (fold A->B, B->A) = {d['temps'][0]:.3f}, {d['temps'][1]:.3f}")
    head = f"{'method':>8} | " + "  ".join(f"{k:>14}" for k in METRICS)
    print(head)
    print("-" * len(head))
    for m in per:
        cells = []
        for k in METRICS:
            fmt = "{:.2f}"
            s = f"{fmt.format(full[m][k])}+-{fmt.format(boots[m][k].std(ddof=1))}"
            s += "*" if k in sig[m] else " "
            cells.append(f"{s:>14}")
        print(f"{m:>8} | " + "  ".join(cells))
    if args.ref:
        print(f"* significantly better than {', '.join(args.ref)} (paired bootstrap, 95%)")

    if args.latex:
        print("\n% LaTeX rows: Acc & NLL & ECE & AdaECE & TS-ECE & TS-AdaECE & IR-ECE & IR-AdaECE")
        for m in per:
            cells = []
            for k in METRICS:
                c = f"{full[m][k]:.2f}$\\pm${boots[m][k].std(ddof=1):.2f}"
                if k in sig[m]:
                    c += "$^{\\ddagger}$"
                cells.append(c)
            print(f"{m} & " + " & ".join(cells) + " \\\\")


if __name__ == "__main__":
    main()
