"""
RQ1 figure from the CSVs written by collect_rq1.py: ECE (top) and accuracy (bottom) over FLOP
reduction for every setting, mean +- std over seeds.

  python plot_rq1.py --csv rq1_*.csv --out rq1_flop_page

Settings are drawn in the order of SETTINGS below; operating points are marked with a star.
"""
import argparse
import csv
import glob

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# setting label (as passed to collect_rq1.py --setting) -> operating point (% FLOP reduction)
SETTINGS = {
    "ResNet-56 / CIFAR-10": 50,
    "ResNet-56 / CIFAR-100": 30,
    "WRN-28-10 / CIFAR-10": 90,
    "WRN-28-10 / CIFAR-100": 70,
    "ResNet-50 / ImageNet": 30,
    "ViT-B/16 / CIFAR-10": 50,
    "ViT-B/16 / CIFAR-100": 10,
}
STYLE = {   # fixed method -> color/marker (validated palette; markers as secondary encoding)
    "GD":   dict(color="#257de0", marker="s"),
    "NS":   dict(color="#00b894", marker="^"),
    "Ours": dict(color="#f47230", marker="o"),
}
ORDER = ["NS", "GD", "Ours"]  # Ours drawn last, on top
GRID = "#e6e6e6"

mpl.rcParams.update({
    "font.family": "sans-serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#888888", "xtick.color": "#666666", "ytick.color": "#666666",
    "axes.labelcolor": "#333333", "text.color": "#191919", "pdf.fonttype": 42,
})


def load(paths):
    rows = []
    for p in paths:
        with open(p) as f:
            for r in csv.DictReader(f):
                for k in ("acc", "nll", "ece", "adaece"):
                    r[k] = float(r[k])
                r["flop"], r["seed"] = int(r["flop"]), int(r["seed"])
                rows.append(r)
    return rows


def agg(rows, setting, method, key):
    """-> sorted flops, means, stds"""
    sel = [r for r in rows if r["setting"] == setting and r["method"] == method]
    flops = sorted({r["flop"] for r in sel})
    vals = [[r[key] for r in sel if r["flop"] == f] for f in flops]
    return flops, [np.mean(v) for v in vals], [np.std(v, ddof=1) if len(v) > 1 else 0.0 for v in vals]


def legend_handles():
    hs = [plt.Line2D([], [], color=STYLE[k]["color"], marker=STYLE[k]["marker"], lw=1.6, ms=5, label=k)
          for k in ["GD", "NS", "Ours"]]
    hs.append(plt.Line2D([], [], color="#999999", lw=1, ls="--", label="Dense"))
    hs.append(plt.Line2D([], [], color="none", marker="*", ms=9, markerfacecolor="none",
                         markeredgecolor="#191919", label="Operating point"))
    return hs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+", required=True, help="CSV files from collect_rq1.py (globs ok)")
    ap.add_argument("--out", default="rq1_flop_page")
    args = ap.parse_args()
    paths = sorted({p for c in args.csv for p in glob.glob(c)})
    rows = load(paths)
    present = [s for s in SETTINGS if any(r["setting"] == s for r in rows)]
    missing = [s for s in SETTINGS if s not in present]
    if missing:
        print("not in the CSVs (skipped):", ", ".join(missing))

    blocks = [present[:4], present[4:]] if len(present) > 4 else [present]
    fig = plt.figure(figsize=(7.2, 3.7 * len(blocks)))
    outer = fig.add_gridspec(len(blocks), 1, hspace=0.32)
    for b, block in enumerate(blocks):
        inner = outer[b].subgridspec(2, 4, hspace=0.12, wspace=0.48)
        for j in range(4):
            if j >= len(block):
                ax = fig.add_subplot(inner[:, j])
                ax.axis("off")
                if j == len(block):
                    ax.legend(handles=legend_handles(), loc="center", frameon=False, fontsize=7.5)
                continue
            s = block[j]
            op = SETTINGS[s]
            for row, (key, ylab) in enumerate([("ece", "ECE (%)"), ("acc", "Accuracy (%)")]):
                ax = fig.add_subplot(inner[row, j])
                ax.grid(axis="y", color=GRID, lw=0.6)
                ax.set_axisbelow(True)
                _, dm, _ = agg(rows, s, "Dense", key)
                if dm:
                    ax.axhline(dm[0], color="#999999", lw=1, ls="--", zorder=1)
                ticks = set()
                for m in ORDER:
                    fl, mu, sd = agg(rows, s, m, key)
                    if not fl:
                        continue
                    ticks |= set(fl)
                    st = STYLE[m]
                    ax.errorbar(fl, mu, yerr=sd, color=st["color"], marker=st["marker"], ms=3.2, lw=1.4,
                                elinewidth=0.7, capsize=1.2, zorder=3 if m == "Ours" else 2,
                                markeredgecolor="white", markeredgewidth=0.5)
                    if m == "Ours" and op in fl:
                        ax.plot(op, mu[fl.index(op)], marker="*", ms=9, markerfacecolor="none",
                                markeredgecolor="#191919", markeredgewidth=0.8, zorder=4)
                ax.set_xticks(sorted(ticks))
                ax.tick_params(labelsize=6.5)
                if row == 0:
                    ax.set_title(s.replace(" / ", "\n"), pad=3, fontsize=7.5)
                    ax.tick_params(labelbottom=False)
                else:
                    ax.set_xlabel("FLOP red. (%)", fontsize=7)
                if j == 0:
                    ax.set_ylabel(ylab, fontsize=7.5)
    fig.savefig(args.out + ".pdf", bbox_inches="tight")
    fig.savefig(args.out + ".png", dpi=200, bbox_inches="tight")
    print("wrote", args.out + ".pdf")


if __name__ == "__main__":
    main()
