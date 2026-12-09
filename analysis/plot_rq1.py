"""
RQ1 figures from the RQ1 tables (mean +- std over seeds; ImageNet: single run, +- bootstrap SE).
Writes two variants:
  rq1_flop.pdf      : ECE (top) and accuracy (bottom) over FLOP reduction, one column per setting
  rq1_tradeoff.pdf  : accuracy (x) vs ECE (y), one curve per method through the FLOP targets
"""
import matplotlib as mpl
import matplotlib.pyplot as plt

mpl.rcParams.update({
    "font.family": "sans-serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#888888", "xtick.color": "#666666", "ytick.color": "#666666",
    "axes.labelcolor": "#333333", "text.color": "#191919",
    "pdf.fonttype": 42,
})

# fixed method -> color/marker (color follows the entity; markers = secondary encoding)
STYLE = {
    "GD":   dict(color="#257de0", marker="s", label="GD"),
    "NS":   dict(color="#00b894", marker="^", label="NS"),
    "Ours": dict(color="#f47230", marker="o", label="Ours"),
}
GRID = "#e6e6e6"

# (acc, acc_sd, ece, ece_sd) per FLOP target; dense = (acc, ece)
D = {
 "ResNet-56 / CIFAR-10": dict(op=50, dense=(92.66, 4.78), flops=[10, 30, 50, 70, 90], m={
   "NS":   [(92.85,.85,4.66,.56),(92.85,.70,4.64,.38),(92.47,.57,4.76,.41),(91.74,.18,4.36,.30),(87.02,.97,3.30,.19)],
   "GD":   [(92.87,.55,4.60,.29),(92.73,.74,4.64,.46),(92.66,.53,4.61,.38),(91.84,.63,4.89,.50),(88.47,.59,3.88,.07)],
   "Ours": [(92.89,.75,4.40,.49),(92.80,.55,4.36,.42),(92.68,.34,3.76,.28),(91.62,.38,4.76,.34),(88.79,.36,3.16,.23)]}),
 "ResNet-56 / CIFAR-100": dict(op=30, dense=(70.75, 13.51), flops=[10, 30, 50, 70, 90], m={
   "NS":   [(71.19,.10,13.73,.32),(70.48,.26,13.87,.10),(69.54,.07,13.56,.22),(67.81,.10,10.79,.67),(56.75,1.16,2.56,.90)],
   "GD":   [(71.30,.12,13.26,.42),(70.69,.22,13.74,.43),(69.80,.21,13.32,.38),(68.15,.45,11.20,.31),(61.14,.55,3.14,.71)],
   "Ours": [(70.52,.08,9.35,.09),(70.20,.56,9.56,.53),(69.49,.55,9.05,.41),(68.54,.21,7.21,.49),(60.62,.44,1.95,.44)]}),
 "WRN-28-10 / CIFAR-10": dict(op=90, dense=(95.87, 2.50), flops=[10, 30, 50, 70, 90], m={
   "NS":   [(95.79,.13,2.60,.13),(95.85,.05,2.59,.04),(95.82,.14,2.57,.16),(95.56,.13,2.73,.06),(95.13,.22,2.88,.14)],
   "GD":   [(95.79,.23,2.67,.16),(95.66,.09,2.77,.08),(95.74,.03,2.69,.05),(95.57,.14,2.79,.14),(95.21,.19,2.92,.13)],
   "Ours": [(95.68,.11,1.44,.44),(95.83,.25,2.48,.21),(95.70,.20,1.14,.36),(95.62,.18,2.51,.10),(95.07,.09,2.92,.02)]}),
 "WRN-28-10 / CIFAR-100": dict(op=70, dense=(80.07, 5.12), flops=[10, 30, 50, 70, 90], m={
   "NS":   [(80.19,.31,6.61,.11),(79.98,.48,6.44,.29),(79.63,.22,6.73,.15),(78.72,.07,7.30,.10),(73.52,.42,9.14,.32)],
   "GD":   [(79.92,.33,6.55,.13),(80.06,.31,6.49,.18),(79.76,.27,6.64,.49),(79.39,.43,6.87,.31),(76.45,.22,10.73,.48)],
   "Ours": [(80.11,.19,6.01,.17),(80.14,.21,6.30,.12),(79.87,.51,6.20,.68),(79.22,.10,6.52,.12),(76.45,.64,3.22,.75)]}),
 "ResNet-50 / ImageNet": dict(op=30, dense=(75.23, 3.38), flops=[30, 50, 70], m={
   "NS":   [(73.40,.20,2.30,.14),(71.92,.21,1.85,.15),(67.45,.20,1.36,.14)],
   "GD":   [(73.44,.20,2.42,.15),(71.96,.20,1.74,.15),(68.44,.20,1.31,.15)],
   "Ours": [(74.26,.20,2.18,.15),(72.55,.21,1.76,.15),(69.31,.20,1.43,.14)]}),
 "ViT-B/16 / CIFAR-10": dict(op=50, dense=(98.94, 0.78), flops=[10, 30, 50, 70, 80], m={
   "GD":   [(98.87,.09,.90,.07),(98.09,.06,1.46,.09),(96.85,.06,2.38,.05),(94.55,.01,3.90,.03),(92.48,.21,5.04,.14)],
   "Ours": [(98.82,.12,.92,.10),(98.48,.18,1.22,.14),(98.14,.04,1.45,.07),(95.95,.20,2.99,.09),(93.52,.16,2.90,.13)]}),
 "ViT-B/16 / CIFAR-100": dict(op=10, dense=(92.83, 3.61), flops=[10, 30, 50, 70, 80], m={
   "GD":   [(92.69,.05,5.16,.03),(91.16,.31,6.31,.24),(87.92,.09,8.64,.18),(81.85,.08,12.39,.22),(75.89,.48,14.09,.60)],
   "Ours": [(91.97,.20,2.78,2.92),(91.31,.14,4.32,.79),(89.55,.46,6.33,.19),(82.19,.64,1.81,.29),(76.90,.52,2.91,.99)]}),
}
ORDER = ["NS", "GD", "Ours"]   # draw Ours last (on top)


def legend_handles():
    hs = [plt.Line2D([], [], color=STYLE[k]["color"], marker=STYLE[k]["marker"], lw=1.6, ms=5,
                     label=STYLE[k]["label"]) for k in ["GD", "NS", "Ours"]]
    hs.append(plt.Line2D([], [], color="#999999", lw=1, ls="--", label="Dense"))
    hs.append(plt.Line2D([], [], color="none", marker="*", ms=9, markerfacecolor="none",
                         markeredgecolor="#191919", label="Operating point"))
    return hs


def fig_flop():
    names = list(D)
    fig, axes = plt.subplots(2, len(names), figsize=(15, 4.1), gridspec_kw=dict(hspace=0.15, wspace=0.42))
    for j, name in enumerate(names):
        d = D[name]
        for row, (vi, si, ylab) in enumerate([(2, 3, "ECE (%)"), (0, 1, "Accuracy (%)")]):
            ax = axes[row, j]
            ax.grid(axis="y", color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            ax.axhline(d["dense"][1 if row == 0 else 0], color="#999999", lw=1, ls="--", zorder=1)
            for k in ORDER:
                if k not in d["m"]:
                    continue
                v = [p[vi] for p in d["m"][k]]
                s = [p[si] for p in d["m"][k]]
                st = STYLE[k]
                ax.errorbar(d["flops"], v, yerr=s, color=st["color"], marker=st["marker"], ms=3.8,
                            lw=1.6, elinewidth=0.8, capsize=1.5, zorder=3 if k == "Ours" else 2,
                            markeredgecolor="white", markeredgewidth=0.6)
            oi = d["flops"].index(d["op"])
            ov = d["m"]["Ours"][oi][vi]
            ax.plot(d["op"], ov, marker="*", ms=11, markerfacecolor="none", markeredgecolor="#191919",
                    markeredgewidth=0.9, zorder=4)
            ax.set_xticks(d["flops"])
            if row == 0:
                ax.set_title(name, pad=4)
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel("FLOP reduction (%)")
            if j == 0:
                ax.set_ylabel(ylab)
    fig.legend(handles=legend_handles(), loc="upper center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, 1.04))
    fig.savefig("rq1_flop.pdf", bbox_inches="tight")
    fig.savefig("rq1_flop.png", dpi=170, bbox_inches="tight")


def fig_tradeoff():
    names = list(D)
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.4), gridspec_kw=dict(hspace=0.42, wspace=0.32))
    axes = axes.ravel()
    for j, name in enumerate(names):
        ax = axes[j]
        d = D[name]
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.plot(*d["dense"], marker="D", ms=5, color="#999999", zorder=2, ls="none")
        for k in ORDER:
            if k not in d["m"]:
                continue
            pts = d["m"][k]
            st = STYLE[k]
            ax.errorbar([p[0] for p in pts], [p[2] for p in pts], xerr=[p[1] for p in pts],
                        yerr=[p[3] for p in pts], color=st["color"], marker=st["marker"], ms=4,
                        lw=1.4, elinewidth=0.6, capsize=1.2, zorder=3 if k == "Ours" else 2,
                        markeredgecolor="white", markeredgewidth=0.6)
        # label the FLOP targets on our curve only (selective direct labels)
        for f, p in zip(d["flops"], d["m"]["Ours"]):
            ax.annotate(f"{f}", (p[0], p[2]), xytext=(4, 3), textcoords="offset points",
                        fontsize=6.5, color="#666666")
        oi = d["flops"].index(d["op"])
        p = d["m"]["Ours"][oi]
        ax.plot(p[0], p[2], marker="*", ms=11, markerfacecolor="none", markeredgecolor="#191919",
                markeredgewidth=0.9, zorder=4)
        ax.set_title(name, pad=4)
        ax.set_xlabel("Accuracy (%)  → better")
        if j % 4 == 0:
            ax.set_ylabel("ECE (%)  ← better")
    ax = axes[-1]
    ax.axis("off")
    hs = legend_handles()
    hs[3] = plt.Line2D([], [], color="#999999", marker="D", ls="none", ms=5, label="Dense")
    ax.legend(handles=hs, loc="center", frameon=False)
    ax.text(0.5, 0.12, "Numbers: FLOP reduction (%)\nof our method; lower right is better",
            ha="center", va="center", fontsize=7, color="#666666", transform=ax.transAxes)
    fig.savefig("rq1_tradeoff.pdf", bbox_inches="tight")
    fig.savefig("rq1_tradeoff.png", dpi=170, bbox_inches="tight")


def fig_flop_page():
    """Page-width layout: two blocks of (ECE row, accuracy row), 4 settings per block."""
    names = list(D)
    blocks = [names[:4], names[4:]]
    fig = plt.figure(figsize=(7.2, 7.4))
    outer = fig.add_gridspec(2, 1, hspace=0.32)
    for b, block in enumerate(blocks):
        inner = outer[b].subgridspec(2, 4, hspace=0.12, wspace=0.48)
        for j in range(4):
            if j >= len(block):
                ax = fig.add_subplot(inner[:, j]); ax.axis("off")
                ax.legend(handles=legend_handles(), loc="center", frameon=False, fontsize=7.5)
                continue
            name = block[j]; d = D[name]
            for row, (vi, si, ylab) in enumerate([(2, 3, "ECE (%)"), (0, 1, "Accuracy (%)")]):
                ax = fig.add_subplot(inner[row, j])
                ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
                ax.axhline(d["dense"][1 if row == 0 else 0], color="#999999", lw=1, ls="--", zorder=1)
                for k in ORDER:
                    if k not in d["m"]:
                        continue
                    st = STYLE[k]
                    ax.errorbar(d["flops"], [p[vi] for p in d["m"][k]], yerr=[p[si] for p in d["m"][k]],
                                color=st["color"], marker=st["marker"], ms=3.2, lw=1.4, elinewidth=0.7,
                                capsize=1.2, zorder=3 if k == "Ours" else 2,
                                markeredgecolor="white", markeredgewidth=0.5)
                oi = d["flops"].index(d["op"])
                ax.plot(d["op"], d["m"]["Ours"][oi][vi], marker="*", ms=9, markerfacecolor="none",
                        markeredgecolor="#191919", markeredgewidth=0.8, zorder=4)
                ax.set_xticks(d["flops"]); ax.tick_params(labelsize=6.5)
                if row == 0:
                    ax.set_title(name.replace(" / ", "\n"), pad=3, fontsize=7.5)
                    ax.tick_params(labelbottom=False)
                else:
                    ax.set_xlabel("FLOP red. (%)", fontsize=7)
                if j == 0:
                    ax.set_ylabel(ylab, fontsize=7.5)
    fig.savefig("rq1_flop_page.pdf", bbox_inches="tight")
    fig.savefig("rq1_flop_page.png", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    fig_flop()
    fig_tradeoff()
    fig_flop_page()
