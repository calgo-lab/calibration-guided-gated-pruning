"""
RQ1 table for ViT-B/16: GD vs ours (+ the dense model as 0% row), mean +- std over seeds.
Same columns and format as wrn_compare.py.

  python vit_compare.py --dataset cifar10  --seeds 0          # one seed: no std
  python vit_compare.py --dataset cifar100 --seeds 0 1 2

Ours at each level = the run chosen in runs/vit_prune/<dataset>/beta_selection_seed0.json
(beta_sel = beta_rec = beta*). All metrics on the TEST set; "TS" = after temperature scaling
fitted on the validation split. NLL first, calibration errors next (raw, after temperature
scaling, after isotonic regression -- IR columns need posthoc_eval.py), accuracy last (the test sets are class-balanced, so accuracy = balanced accuracy).
Arrows on the ours rows: direction of the change of the MEAN vs GD (lower is better for all
metrics except accuracy). With few seeds, look at the std before reading anything into a gap.
Pruned channels = channels removed from the 56,064 gated channels of the dense ViT-B/16
(12 x (768 attention inputs + 768 MLP inputs + 3072 MLP hidden) + 768 classifier inputs).
IR columns need: python posthoc_eval.py --root runs/vit_ft/<dataset> --dense runs/vit_dense/<dataset>_vit-base_seed*.pt
Writes results/vit_<dataset>_rq1.csv and .tex
"""
import argparse
import csv
import json
import os
import statistics

MODELS = {  # --model: (dense tag, depth, dim, mlp, folder prefix)
    "base": ("vit-base", 12, 768, 3072, "vit"),
    "large": ("vit-large", 24, 1024, 4096, "vitl")}
TOTAL = 12 * (768 + 768 + 3072) + 768  # set in main() from --model
ALL_METRICS = {  # key: (label, source, decimals)
    "nll": ("NLL", "test", 2), "ece": ("ECE", "test", 2), "adaece": ("AdaECE", "test", 2),
    "acc": ("Acc", "test", 2),
    "ts_ece": ("TS-ECE", "test_ts", 2), "ts_adaece": ("TS-AdaECE", "test_ts", 2),
    "ir_ece": ("IR-ECE", "ir", 2), "ir_adaece": ("IR-AdaECE", "ir", 2)}
TABLES = {  # RQ1: trade-off (no post-hoc step); posthoc: RQ4 (after TS / isotonic regression)
    "rq1": ["nll", "ece", "adaece", "acc"],
    "posthoc": ["ts_ece", "ts_adaece", "ir_ece", "ir_adaece"]}
METRICS = []
PSFX = ""



def load(p):
    with open(p) as f:
        return json.load(f)


def total_channels(m):
    return TOTAL


def pruned(m):
    a = m.get("arch")
    if not a or "hiddens" not in a:
        return None
    return TOTAL - (sum(a["attn_ins"]) + sum(a["mlp_ins"]) + sum(a["hiddens"]) + a["n_fin"])


def value(m, key, src):
    k = key[3:] if key[:3] in ("ts_", "ir_") else key
    if src == "test_ts" and PSFX:  # TS from test cross-fitting, not the val-fitted TS of metrics.json
        return (m.get("_posthoc") or {}).get("ts", {}).get(k)
    if src == "ir":
        return (m.get("_posthoc") or {}).get("ir", {}).get(k)
    return m.get(src, {}).get(k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cifar10", choices=["cifar10", "cifar100"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--out", default="results")
    ap.add_argument("--table", default="rq1", choices=["rq1", "posthoc"],
                    help="rq1: NLL, ECE, AdaECE, Acc | posthoc: TS-/IR-ECE and -AdaECE")
    ap.add_argument("--model", default="base", choices=list(MODELS),
                    help="base: runs/vit_* | large: runs/vitl_* (ViT-L/16)")
    ap.add_argument("--no-dense", action="store_true", help="hide the dense (0%%) row")
    ap.add_argument("--posthoc-fit", default="testcv", choices=["val", "testcv"],
                    help="posthoc table: TS / IR fitted on validation (posthoc.json) or by 2-fold "
                         "cross-fitting on the test set (posthoc_testcv.json)")
    ap.add_argument("--ours-suffix", default="_calval",
                    help="folder suffix of our runs: _calval = SB-ECE on validation images (current method); "
                         "'' = old runs with SB-ECE on training batches")
    args = ap.parse_args()
    METRICS[:] = [(k, *ALL_METRICS[k]) for k in TABLES[args.table]]
    global PSFX, TOTAL
    dense_tag, depth, dim, mlp, pre = MODELS[args.model]
    TOTAL = depth * (dim + dim + mlp) + dim
    PSFX = "_testcv" if args.posthoc_fit == "testcv" else ""
    ds = args.dataset
    sel = load(f"runs/{pre}_prune/{ds}/beta_selection_seed0.json")["levels"]
    levels = sorted(int(t) for t in sel)

    rows, no_ph = [], []
    arch_name = "vit" if args.model == "base" else "vitl"
    if not args.no_dense:
        druns = []
        for s in args.seeds:
            p = f"runs/{pre}_dense/{ds}_{dense_tag}_seed{s}_metrics.json"
            ph = f"runs/{pre}_dense/{ds}_{dense_tag}_seed{s}_posthoc{PSFX}.json"
            if os.path.exists(p):
                m = load(p)
                m["_posthoc"] = load(ph) if os.path.exists(ph) else None
            elif os.path.exists(ph):  # no training metrics -> use the post-hoc evaluation of the dense checkpoint
                q = load(ph)
                m = {"test": q["raw"], "test_ts": q["ts"], "_posthoc": q}
            else:
                print(f"missing dense seed {s}: {p} -> python posthoc_eval.py --dense "
                      f"runs/{pre}_dense/{ds}_{dense_tag}_seed{s}.pt")
                continue
            if m["_posthoc"] is None:
                no_ph.append(ph)
            druns.append(m)
        if druns:
            row = {"level": 0, "method": "dense", "beta": "", "n": len(druns)}
            for key, _, src, _ in METRICS:
                vals = [v for v in (value(m, key, src) for m in druns) if v is not None]
                row[key] = statistics.mean(vals) if vals else None
                row[key + "_std"] = statistics.stdev(vals) if len(vals) > 1 else None
            row["flops_reduction"], row["pruned_pct"] = 0.0, 0.0
            rows.append(row)
    for t in levels:
        b = f"{sel[str(t)]['beta']:.1f}"
        for name, sub in (("GD", "gd_seed{s}/f{t}_brec0"),
                          ("ours", f"ours_b{b}_seed{{s}}/f{{t}}_brec{b}{args.ours_suffix}")):
            runs = []
            for s in args.seeds:
                p = os.path.join(f"runs/{pre}_ft", ds, sub.format(s=s, t=t), "metrics.json")
                if os.path.exists(p):
                    m = load(p)
                    ph = os.path.join(os.path.dirname(p), f"posthoc{PSFX}.json")
                    m["_posthoc"] = load(ph) if os.path.exists(ph) else None
                    if m["_posthoc"] is None:
                        no_ph.append(os.path.dirname(p))
                    runs.append(m)
                else:
                    print(f"missing: {p}")
            if not runs:
                continue
            row = {"level": t, "method": name, "beta": b if name == "ours" else "", "n": len(runs)}
            for key, _, src, _ in METRICS:
                vals = [v for v in (value(m, key, src) for m in runs) if v is not None]
                row[key] = statistics.mean(vals) if vals else None
                row[key + "_std"] = statistics.stdev(vals) if len(vals) > 1 else None
            red = [m.get("flops_reduction") for m in runs if m.get("flops_reduction") is not None]
            row["flops_reduction"] = 100 * statistics.mean(red) if red else float(t)
            pc = [x for x in (pruned(m) for m in runs) if x is not None]
            row["pruned_pct"] = 100 * statistics.mean(pc) / total_channels(runs[0]) if pc else None
            rows.append(row)

    def fmt(v, sd, d):
        if v is None:
            return "nan"
        return f"{v:.{d}f}" + (f"±{sd:.{d}f}" if sd is not None else "")

    w = 15
    hdr = f"{'level':>5} {'method':>6} {'n':>2} | " + " ".join(f"{lab:>{w + 1}}" for _, lab, _, _ in METRICS) + " | pruned"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        gd = next((x for x in rows if x["level"] == r["level"] and x["method"] == "GD"), None) \
            if r["method"] == "ours" else None
        cells = []
        for key, _, _, d in METRICS:
            c = fmt(r[key], r[key + "_std"], d)
            a = " "
            if gd and r[key] is not None and gd[key] is not None and round(r[key], d) != round(gd[key], d):
                a = "↑" if round(r[key], d) > round(gd[key], d) else "↓"
            cells.append(f"{c:>{w}}{a}")
        pc = "" if r["pruned_pct"] is None else f"{r['pruned_pct']:5.1f}%"
        print(f"{r['level']:4d}% {r['method']:>6} {r['n']:>2} | " + " ".join(cells) + f" | {pc}")
        if r["method"] in ("ours", "dense"):
            print()
    print(f"mean ± std over seeds {args.seeds}; arrows: change of the displayed mean vs GD "
          "(accuracy should go up, everything else down)")
    print("TS = temperature scaling, IR = isotonic regression ("
          + ("both fitted by 2-fold cross-fitting on the test set)" if PSFX else "both fitted on validation, evaluated on test)"))
    if no_ph and args.table == "posthoc":
        print(f"\nIR columns incomplete: {len(no_ph)} runs have no posthoc results -> "
              f"python posthoc_eval.py --root runs/{pre}_ft/{ds} --dense runs/{pre}_dense/{ds}_{dense_tag}_seed*.pt"
              + (" --fit-on testcv" if PSFX else ""))

    os.makedirs(args.out, exist_ok=True)
    base = os.path.join(args.out, f"{arch_name}_{ds}_{args.table}")
    with open(base + ".csv", "w", newline="") as f:
        cw = csv.DictWriter(f, fieldnames=[k for k in rows[0]])
        cw.writeheader()
        cw.writerows(rows)
    tex = [r"\begin{tabular}{rl" + "r" * len(METRICS) + "}", r"\toprule",
           r"FLOPs red. & Method & " + " & ".join(lab for _, lab, _, _ in METRICS) + r" \\", r"\midrule"]
    # best value per level and column in bold (lower is better, except accuracy); dense is not ranked
    best = {}
    for lvl in {r["level"] for r in rows if r["method"] != "dense"}:
        group = [r for r in rows if r["level"] == lvl and r["method"] != "dense"]
        for key, _, _, d in METRICS:
            vals = [round(r[key], d) for r in group if r[key] is not None]
            if vals:
                best[(lvl, key)] = max(vals) if key == "acc" else min(vals)
    prev = None
    for r in rows:
        cells = []
        for key, _, _, d in METRICS:
            v, sd = r[key], r[key + "_std"]
            if v is None:
                cells.append("--")
                continue
            c = f"{v:.{d}f}"
            if r["method"] != "dense" and best.get((r["level"], key)) == round(v, d):
                c = rf"\textbf{{{c}}}"
            if sd is not None:
                c += rf"\,$\pm$\,{sd:.{d}f}"
            cells.append(c)
        name = {"GD": "GD", "NS": "NS", "ours": "Ours", "dense": "Dense"}[r["method"]]
        lvl = "" if r["level"] == prev else f"{r['level']}\\%"
        prev = r["level"]
        tex.append(f"{lvl} & {name} & " + " & ".join(cells) + r" \\")
        if r["method"] in ("ours", "dense"):
            tex.append(r"\midrule")
    tex[-1] = r"\bottomrule"
    tex.append(r"\end{tabular}")
    with open(base + ".tex", "w") as f:
        f.write("\n".join(tex) + "\n")
    print(f"saved {base}.csv and .tex")


if __name__ == "__main__":
    main()
