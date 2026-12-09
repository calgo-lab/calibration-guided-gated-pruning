"""
RQ1 table for ResNet-50 / ImageNet (single seed): dense, NS, GD, ours at 30/50/70% FLOP reduction.

  python r50_compare.py
  python r50_compare.py --ours-suffix ""      # LaTeX "Ours" row from the old runs (SB-ECE on training batches)

Ours uses the beta chosen per level in runs/prune/imagenet/beta_selection_seed0.json.
The terminal shows both versions of ours (old / val); the LaTeX table uses --ours-suffix
(default _calval; falls back to the old run, marked with a double dagger, if the val run is missing).
Uncertainty: single seed -> use r50_bootstrap.py for paired confidence intervals.
Writes results/r50_imagenet_rq1.tex
"""
import argparse
import json
import os


def load(p):
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", type=int, nargs="+", default=[30, 50, 70])
    ap.add_argument("--ours-suffix", default="_calval")
    ap.add_argument("--selection", default="runs/prune/imagenet/beta_selection_seed0.json")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    F = "runs/ft/imagenet"
    sel = load(args.selection)["levels"]
    keys = [("acc", 2), ("nll", 3), ("ece", 2), ("adaece", 2)]

    dense = load("runs/dense/imagenet_r50_seed0_metrics.json")
    print(f"{'lvl':>4} {'method':>12} {'Acc':>6} {'NLL':>6} {'ECE':>6} {'AdaECE':>7} {'FLOP red':>8}")

    def show(lvl, name, m):
        if m is None:
            print(f"{lvl:>4} {name:>12}   not done")
            return
        t = m["test"]
        fr = m.get("flops_reduction")
        frs = f"{100 * fr:7.1f}%" if isinstance(fr, (int, float)) else ""
        print(f"{lvl:>4} {name:>12} {t['acc']:6.2f} {t['nll']:6.3f} {t['ece']:6.2f} {t['adaece']:7.2f} {frs:>8}")

    show("0%", "dense", dense)
    print()
    tex_rows = []
    for L in args.levels:
        b = f"{sel[str(L)]['beta']:.1f}"
        ns = load(f"{F}/ns_seed0/f{L}_brec0/metrics.json")
        gd = load(f"{F}/gd_seed0/f{L}_brec0/metrics.json")
        old = load(f"{F}/ours_b{b}_seed0/f{L}_brec{b}/metrics.json")
        new = load(f"{F}/ours_b{b}_seed0/f{L}_brec{b}_calval/metrics.json")
        show(f"{L}%", "NS", ns)
        show(f"{L}%", "GD", gd)
        show(f"{L}%", f"ours old b{b}", old)
        show(f"{L}%", f"ours val b{b}", new)
        print()
        ours, mark = (new, "") if args.ours_suffix == "_calval" else (old, "")
        if args.ours_suffix == "_calval" and new is None and old is not None:
            ours, mark = old, r"$^{\ddagger}$"
        tex_rows.append((L, [("NS", ns, ""), ("GD", gd, ""), ("Ours", ours, mark)]))

    def cells(m, group):
        if m is None:
            return ["--"] * len(keys)
        out = []
        for k, d in keys:
            v = m["test"][k]
            vals = [g["test"][k] for g in group if g is not None]
            best = max(vals) if k == "acc" else min(vals)
            c = f"{v:.{d}f}"
            out.append(rf"\textbf{{{c}}}" if round(v, d) == round(best, d) else c)
        return out

    tex = [r"\begin{tabular}{c l c c c c}", r"\toprule",
           r"FLOP Red. & Method & Acc. $\uparrow$ & NLL $\downarrow$ & ECE $\downarrow$ & AdaECE $\downarrow$ \\",
           r"(\%) & & (\%) & & (\%) & (\%) \\", r"\midrule"]
    if dense:
        t = dense["test"]
        tex.append(f"0 & Dense & {t['acc']:.2f} & {t['nll']:.3f} & {t['ece']:.2f} & {t['adaece']:.2f} \\\\")
        tex.append(r"\midrule")
    for L, rows in tex_rows:
        group = [m for _, m, _ in rows]
        for i, (name, m, mark) in enumerate(rows):
            lvl = rf"\multirow{{3}}{{*}}{{{L}}}" if i == 0 else ""
            tex.append(f"{lvl} & {name}{mark} & " + " & ".join(cells(m, group)) + r" \\")
        tex.append(r"\midrule")
    tex[-1] = r"\bottomrule"
    tex.append(r"\end{tabular}")
    os.makedirs(args.out, exist_ok=True)
    p = os.path.join(args.out, "r50_imagenet_rq1.tex")
    with open(p, "w") as f:
        f.write("\n".join(tex) + "\n")
    print(f"saved {p}  (best value per level in bold; single seed -> CIs from r50_bootstrap.py)")


if __name__ == "__main__":
    main()
