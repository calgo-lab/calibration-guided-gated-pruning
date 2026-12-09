"""
RQ1 table for ResNet-50 / ImageNet with bootstrap uncertainty (one training run per method).

  python r50_bootstrap_table.py                 # 1000 rounds
  python r50_bootstrap_table.py --rounds 2000

Every round resamples the 50,000 test images ONCE and evaluates dense, NS, GD and ours on the
same resample (paired). Each cell = value on the full test set +- bootstrap std (= standard
error over test images). This is evaluation uncertainty, not training variance (single seed).
Significance: 95% interval of the paired difference ours - GD and ours - NS; marked in the
terminal (g / n) and with a dagger in the LaTeX when it excludes 0 in ours' favour.
Ours = beta chosen per level in runs/prune/imagenet/beta_selection_seed0.json, calval runs.
Writes results/r50_imagenet_bootstrap.tex and .json
"""
import argparse
import json
import os

import numpy as np

N_BINS = 15
TOTAL_CH = 7552  # prunable channels of ResNet-50: conv1 + conv2 outputs of the 16 bottlenecks
KEYS = [("acc", "Acc.", 2, True), ("nll", "NLL", 2, False), ("ece", "ECE", 2, False), ("adaece", "AdaECE", 2, False)]


def ece_eqwidth(conf, correct):
    edges = np.linspace(0, 1, N_BINS + 1)
    b = np.clip(np.searchsorted(edges, conf, side="left") - 1, 0, N_BINS - 1)
    cnt = np.bincount(b, minlength=N_BINS)
    sc = np.bincount(b, weights=conf, minlength=N_BINS)
    sa = np.bincount(b, weights=correct, minlength=N_BINS)
    m = cnt > 0
    return 100.0 * np.sum(np.abs(sa[m] - sc[m])) / len(conf)


def ece_adaptive(conf, correct):
    order = np.argsort(conf, kind="stable")
    err = 0.0
    for idx in np.array_split(order, N_BINS):
        if len(idx):
            err += len(idx) * abs(correct[idx].mean() - conf[idx].mean())
    return 100.0 * err / len(conf)


def metrics(d, idx):
    conf, corr, nll = d["conf"][idx], d["correct"][idx].astype(np.float64), d["nll"][idx]
    return {"acc": 100.0 * corr.mean(), "nll": float(nll.mean()),
            "ece": ece_eqwidth(conf, corr), "adaece": ece_adaptive(conf, corr)}


def load(run):
    p = os.path.join(run, "test_samples.npz")
    if not os.path.exists(p):
        return None
    z = np.load(p)
    return {k: z[k] for k in ("labels", "conf", "correct", "nll")}


def ch_kept(run):
    """% of prunable channels kept, from the widths stored in the pruned checkpoint of the run."""
    try:
        import torch
        m = json.load(open(os.path.join(run, "metrics.json")))
        ck = torch.load(m["source_ckpt"], map_location="cpu")
        return 100.0 * sum(c1 + c2 for c1, c2 in ck["widths"]) / TOTAL_CH
    except Exception as e:  # missing file / older checkpoint format
        print(f"  (channels unknown for {run}: {type(e).__name__})")
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", type=int, nargs="+", default=[30, 50, 70])
    ap.add_argument("--rounds", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ours-suffix", default="_calval")
    ap.add_argument("--dense", default="runs/dense/imagenet_r50_eval")
    ap.add_argument("--selection", default="runs/prune/imagenet/beta_selection_seed0.json")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    F = "runs/ft/imagenet"
    sel = json.load(open(args.selection))["levels"]

    dense = load(args.dense)
    if dense is None:
        print(f"note: no {args.dense}/test_samples.npz -> dense row without bootstrap std")
    rng = np.random.default_rng(args.seed)
    results = {}
    for L in args.levels:
        b = f"{sel[str(L)]['beta']:.1f}"
        runs = {"NS": f"{F}/ns_seed0/f{L}_brec0", "GD": f"{F}/gd_seed0/f{L}_brec0",
                "Ours": f"{F}/ours_b{b}_seed0/f{L}_brec{b}{args.ours_suffix}"}
        data = {m: load(r) for m, r in runs.items()}
        for m, d in data.items():
            if d is None:
                print(f"missing: {runs[m]}/test_samples.npz")
        data = {m: d for m, d in data.items() if d is not None}
        if dense is not None:
            data["Dense"] = dense
        if not data:
            continue
        labels = next(iter(data.values()))["labels"]
        for m, d in data.items():
            assert np.array_equal(d["labels"], labels), f"{m}: different test set / order"
        n = len(labels)
        point = {m: metrics(d, np.arange(n)) for m, d in data.items()}
        boot = {m: {k: [] for k, *_ in KEYS} for m in data}
        for _ in range(args.rounds):
            idx = rng.integers(0, n, n)
            for m, d in data.items():
                r = metrics(d, idx)
                for k, *_ in KEYS:
                    boot[m][k].append(r[k])
        res = {}
        for m in data:
            res[m] = {k: {"value": point[m][k], "std": float(np.std(boot[m][k], ddof=1))} for k, *_ in KEYS}
            res[m]["ch_kept"] = 100.0 if m == "Dense" else ch_kept(runs[m])
        if "Ours" in data:  # paired differences
            for base in ("GD", "NS"):
                if base not in data:
                    continue
                for k, _, _, higher in KEYS:
                    diff = np.array(boot["Ours"][k]) - np.array(boot[base][k])
                    lo, hi = np.percentile(diff, [2.5, 97.5])
                    better = (lo > 0) if higher else (hi < 0)
                    worse = (hi < 0) if higher else (lo > 0)
                    res["Ours"][k][f"vs_{base}"] = {"diff": point["Ours"][k] - point[base][k],
                                                    "ci95": [float(lo), float(hi)],
                                                    "better": bool(better), "worse": bool(worse)}
        results[L] = res

    # terminal
    print(f"\nResNet-50 / ImageNet, value on the full test set +- bootstrap std ({args.rounds} rounds, paired)")
    print(f"{'lvl':>4} {'method':>6} {'ch kept':>8} | " + " ".join(f"{lab:>16}" for _, lab, _, _ in KEYS))
    first = True
    for L, res in results.items():
        for m in ("Dense", "NS", "GD", "Ours"):
            if m not in res or (m == "Dense" and not first):
                continue
            cells = []
            for k, _, d, _ in KEYS:
                c = res[m][k]
                mark = ""
                if m == "Ours":
                    mark = "".join(t for t, base in (("g", "GD"), ("n", "NS"))
                                   if c.get(f"vs_{base}", {}).get("better"))
                cells.append(f"{c['value']:.{d}f}±{c['std']:.{d}f}{mark:<2}")
            ck = res[m]["ch_kept"]
            print(f"{0 if m == 'Dense' else L:3d}% {m:>6} {'' if ck is None else f'{ck:.1f}%':>8} | "
                  + " ".join(f"{x:>16}" for x in cells))
        first = False
        print()
    print("g / n = ours significantly better than GD / NS (paired 95% interval excludes 0)")
    for L, res in results.items():
        if "Ours" in res:
            for base in ("GD", "NS"):
                parts = [f"{k} {res['Ours'][k][f'vs_{base}']['diff']:+.3f} "
                         f"[{res['Ours'][k][f'vs_{base}']['ci95'][0]:+.3f}, {res['Ours'][k][f'vs_{base}']['ci95'][1]:+.3f}]"
                         for k, *_ in KEYS if f"vs_{base}" in res["Ours"][k]]
                if parts:
                    print(f"  {L}% ours - {base}: " + " | ".join(parts))

    # LaTeX (rows in the same order as the CIFAR tables: NS, GD, Ours)
    os.makedirs(args.out, exist_ok=True)
    tex = [r"\begin{tabular}{c l c c c c c}", r"\toprule",
           r"FLOP Red. & Method & Ch. kept$^{\dagger}$ & Acc. $\uparrow$ & NLL $\downarrow$ & ECE $\downarrow$ & AdaECE $\downarrow$ \\",
           r"(\%) & & (\%) & (\%) & & (\%) & (\%) \\", r"\midrule"]
    dense_done = False
    for L, res in results.items():
        if "Dense" in res and not dense_done:
            c = res["Dense"]
            tex.append("0 & Dense & 100 & " + " & ".join(f"{c[k]['value']:.{d}f}$\\pm${c[k]['std']:.{d}f}"
                                                   for k, _, d, _ in KEYS) + r" \\")
            tex.append(r"\midrule")
            dense_done = True
        methods = [m for m in ("NS", "GD", "Ours") if m in res]
        best = {}
        for k, _, d, higher in KEYS:
            vals = [round(res[m][k]["value"], d) for m in methods]
            best[k] = max(vals) if higher else min(vals)
        for i, m in enumerate(methods):
            cells = []
            for k, _, d, _ in KEYS:
                c = res[m][k]
                v = f"{c['value']:.{d}f}"
                if round(c["value"], d) == best[k]:
                    v = rf"\textbf{{{v}}}"
                v += rf"$\pm${c['std']:.{d}f}"
                if m == "Ours" and (c.get("vs_GD", {}).get("better") and c.get("vs_NS", {}).get("better", True)):
                    v += r"$^{\ddagger}$"
                cells.append(v)
            lvl = rf"\multirow{{{len(methods)}}}{{*}}{{{L}}}" if i == 0 else ""
            ck = res[m]["ch_kept"]
            tex.append(f"{lvl} & {m} & {'[.]' if ck is None else f'{ck:.1f}'} & " + " & ".join(cells) + r" \\")
        tex.append(r"\midrule")
    tex[-1] = r"\bottomrule"
    tex.append(r"\end{tabular}")
    with open(os.path.join(args.out, "r50_imagenet_bootstrap.tex"), "w") as f:
        f.write("\n".join(tex) + "\n")
    with open(os.path.join(args.out, "r50_imagenet_bootstrap.json"), "w") as f:
        json.dump({str(k): v for k, v in results.items()}, f, indent=2)
    print(f"\nsaved {args.out}/r50_imagenet_bootstrap.tex and .json"
          "\n(LaTeX: double dagger = ours significantly better than GD and NS, paired 95% bootstrap interval)")


if __name__ == "__main__":
    main()
