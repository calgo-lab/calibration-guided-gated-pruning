"""
RQ2 ablation for ResNet-50 / ImageNet at one FLOP level, with bootstrap uncertainty
(helpers shared with r50_bootstrap_table.py).

  python r50_ablation_table.py                   # 30%, beta 0.1, 1000 rounds

Cells (single training run each; +- = paired bootstrap standard error over test images):
  GD                      runs/ft/imagenet/gd_seed0/f30_brec0
  GD + calib. recovery    runs/ablation/imagenet/recovery_only_seed0/f30_calval
  NS                      runs/ft/imagenet/ns_seed0/f30_brec0
  NS + calib. recovery    runs/ablation/imagenet/ns_recovery_seed0/f30_calval
  Ours w/o calib. rec.    runs/ablation/imagenet/selection_only_seed0/f30
  Ours (full)             runs/ft/imagenet/ours_b0.1_seed0/f30_brec0.1_calval
Writes results/r50_imagenet_ablation_f30.tex

Original description of the shared helpers: RQ1 table for ResNet-50 / ImageNet with bootstrap uncertainty (one training run per method).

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
    ap.add_argument("--level", type=int, default=30)
    ap.add_argument("--beta", default="0.1")
    ap.add_argument("--rounds", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    F, A, L, B = "runs/ft/imagenet", "runs/ablation/imagenet", args.level, args.beta
    cells = [("GD", False, False, f"{F}/gd_seed0/f{L}_brec0"),
             (r"GD + calib.\ recovery", False, True, f"{A}/recovery_only_seed0/f{L}_calval"),
             ("NS", None, False, f"{F}/ns_seed0/f{L}_brec0"),
             (r"NS + calib.\ recovery", None, True, f"{A}/ns_recovery_seed0/f{L}_calval"),
             (r"Ours w/o calib.\ recovery", True, False, f"{A}/selection_only_seed0/f{L}"),
             ("Ours (full)", True, True, f"{F}/ours_b{B}_seed0/f{L}_brec{B}_calval")]
    data = {}
    for name, _, _, run in cells:
        d = load(run)
        if d is None:
            print(f"missing: {run}/test_samples.npz")
        else:
            data[name] = d
    if not data:
        return
    labels = next(iter(data.values()))["labels"]
    for name, d in data.items():
        assert np.array_equal(d["labels"], labels), f"{name}: different test set / order"
    n = len(labels)
    rng = np.random.default_rng(args.seed)
    point = {m: metrics(d, np.arange(n)) for m, d in data.items()}
    boot = {m: {k: [] for k, *_ in KEYS} for m in data}
    for _ in range(args.rounds):
        idx = rng.integers(0, n, n)
        for m, d in data.items():
            r = metrics(d, idx)
            for k, *_ in KEYS:
                boot[m][k].append(r[k])
    std = {m: {k: float(np.std(boot[m][k], ddof=1)) for k, *_ in KEYS} for m in data}

    print(f"\nImageNet ablation at {L}% (beta {B}): value on the full test set +- bootstrap std ({args.rounds} rounds)")
    print(f"{'cell':>28} | " + " ".join(f"{lab:>14}" for _, lab, _, _ in KEYS))
    for name, *_ in cells:
        if name in data:
            print(f"{name.replace(chr(92) + ' ', ' '):>28} | " + " ".join(
                f"{point[name][k]:.{d}f}±{std[name][k]:.{d}f}".rjust(14) for k, _, d, _ in KEYS))

    # LaTeX: same layout as the CIFAR ablation tables; best calibration value (NLL, ECE, AdaECE) in bold
    best = {}
    for k, _, d, higher in KEYS:
        if k != "acc":
            best[k] = min(round(point[m][k], d) for m in data)
    ck, cx = r"\checkmark", r"$\times$"
    tex = [r"\begin{tabular}{l c c c c c c}", r"\toprule",
           r"Configuration & Calib. & Calib. & Acc. $\uparrow$ & NLL $\downarrow$ & ECE $\downarrow$ & AdaECE $\downarrow$ \\",
           r" & selection & recovery & (\%) & & (\%) & (\%) \\", r"\midrule"]
    for i, (name, sel, rec, _) in enumerate(cells):
        if name not in data:
            continue
        if i in (2, 4):
            tex.append(r"\midrule")
        cs = []
        for k, _, d, _ in KEYS:
            v = rf"{point[name][k]:.{d}f}$\pm${std[name][k]:.{d}f}"
            if k in best and round(point[name][k], d) == best[k]:
                v = rf"\textbf{{{v}}}"
            cs.append(v)
        sel_c = "--" if sel is None else (ck if sel else cx)
        tex.append(f"{name} & {sel_c} & {ck if rec else cx} & " + " & ".join(cs) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    os.makedirs(args.out, exist_ok=True)
    p = os.path.join(args.out, f"r50_imagenet_ablation_f{L}.tex")
    with open(p, "w") as f:
        f.write("\n".join(tex) + "\n")
    print(f"\nsaved {p}")


if __name__ == "__main__":
    main()
