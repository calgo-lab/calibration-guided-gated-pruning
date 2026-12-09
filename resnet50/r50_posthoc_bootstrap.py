"""
Bootstrap uncertainty for the ImageNet post-hoc results (RQ4): reads the per-image files written by
r50_posthoc.py and resamples the 50,000 test images (paired: the same resample for every model).
Each cell = value on the full test set +- bootstrap std.

  python r50_posthoc_bootstrap.py --levels 30
  python r50_posthoc_bootstrap.py                 # 30, 50, 70

Writes results/r50_imagenet_posthoc_bootstrap.tex
"""
import argparse
import json
import os

import numpy as np

from r50_bootstrap_table import ece_eqwidth, ece_adaptive

COLS = [("raw", "ece", "ECE"), ("ts", "ece", "TS-ECE"), ("ts", "adaece", "TS-AdaECE"),
        ("ir", "ece", "IR-ECE"), ("ir", "adaece", "IR-AdaECE")]


def cell(z, tag, metric, idx):
    conf, corr = z[f"conf_{tag}"][idx].astype(np.float64), z[f"correct_{tag}"][idx].astype(np.float64)
    return ece_eqwidth(conf, corr) if metric == "ece" else ece_adaptive(conf, corr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", type=int, nargs="+", default=[30, 50, 70])
    ap.add_argument("--rounds", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--selection", default="runs/prune/imagenet/beta_selection_seed0.json")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    F = "runs/ft/imagenet"
    sel = json.load(open(args.selection))["levels"]
    runs = [("Dense", 0, "runs/dense/imagenet_r50_posthoc_testcv_samples.npz")]
    for L in args.levels:
        b = f"{sel[str(L)]['beta']:.1f}"
        for m, d in [("NS", f"ns_seed0/f{L}_brec0"), ("GD", f"gd_seed0/f{L}_brec0"),
                     ("Ours", f"ours_b{b}_seed0/f{L}_brec{b}_calval")]:
            runs.append((m, L, f"{F}/{d}/posthoc_testcv_samples.npz"))
    data = []
    for m, L, p in runs:
        if os.path.exists(p):
            data.append((m, L, dict(np.load(p))))
        else:
            print(f"missing: {p}  -> python r50_posthoc.py --levels {L if L else 30} --force")
    if not data:
        return
    n = len(data[0][2]["labels"])
    rng = np.random.default_rng(args.seed)
    point = [[cell(z, t, k, np.arange(n)) for t, k, _ in COLS] for _, _, z in data]
    boot = [[[] for _ in COLS] for _ in data]
    for _ in range(args.rounds):
        idx = rng.integers(0, n, n)
        for i, (_, _, z) in enumerate(data):
            for j, (t, k, _) in enumerate(COLS):
                boot[i][j].append(cell(z, t, k, idx))
    std = [[float(np.std(boot[i][j], ddof=1)) for j in range(len(COLS))] for i in range(len(data))]

    print(f"\nResNet-50 / ImageNet post-hoc, value on the full test set +- bootstrap std ({args.rounds} rounds, paired)")
    print(f"{'lvl':>4} {'method':>6} | " + " ".join(f"{c[2]:>13}" for c in COLS))
    for i, (m, L, _) in enumerate(data):
        print(f"{L:3d}% {m:>6} | " + " ".join(f"{point[i][j]:.2f}+-{std[i][j]:.2f}".rjust(13) for j in range(len(COLS))))

    tex = [r"\begin{tabular}{c l c c c c c}", r"\toprule",
           r"FLOP Red. & Method & ECE & TS-ECE & TS-AdaECE & IR-ECE & IR-AdaECE \\",
           r"(\%) & & (\%) & (\%) & (\%) & (\%) & (\%) \\", r"\midrule"]
    levels = sorted({L for _, L, _ in data})
    for L in levels:
        rows = [i for i, (_, l, _) in enumerate(data) if l == L]
        best = [min(round(point[i][j], 2) for i in rows) for j in range(len(COLS))]
        for k, i in enumerate(rows):
            m = data[i][0]
            cs = []
            for j in range(len(COLS)):
                v = f"{point[i][j]:.2f}"
                if m != "Dense" and round(point[i][j], 2) == best[j]:
                    v = rf"\textbf{{{v}}}"
                cs.append(v + rf"$\pm${std[i][j]:.2f}")
            lvl = (rf"\multirow{{{len(rows)}}}{{*}}{{{L}}}" if k == 0 else "") if L else "0"
            tex.append(f"{lvl} & {m} & " + " & ".join(cs) + r" \\")
        tex.append(r"\midrule")
    tex[-1] = r"\bottomrule"
    tex.append(r"\end{tabular}")
    os.makedirs(args.out, exist_ok=True)
    p = os.path.join(args.out, "r50_imagenet_posthoc_bootstrap.tex")
    with open(p, "w") as f:
        f.write("\n".join(tex) + "\n")
    print(f"\nsaved {p}")


if __name__ == "__main__":
    main()
