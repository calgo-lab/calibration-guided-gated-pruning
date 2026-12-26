"""
ViT version of wrn_ablation.py (defaults: runs/vit_ft, runs/vit_ablation, no NS rows).

  python vit_ablation.py --dataset cifar10 --level 50 --beta 1.0 --seeds 0 1 2

2x2 ablation at one FLOP level: where does SB-ECE help -- in selection (pruning), in recovery
(fine-tuning), or only in both?

  row               pruned model          fine-tuning       folder
  GD                gd_seed{s}            beta_rec = 0      runs/ft/{ds}/gd_seed{s}/f{L}_brec0
  Selection only    ours_b{B}_seed{s}     beta_rec = 0      runs/ablation/{ds}/selection_only_seed{s}/f{L}
  Recovery only     gd_seed{s}            beta_rec = B      runs/ablation/{ds}/recovery_only_seed{s}/f{L}_calval
  Ours (both)       ours_b{B}_seed{s}     beta_rec = B      runs/ft/{ds}/ours_b{B}_seed{s}/f{L}_brec{B}_calval
  (both with --cal-from-val; --suffix '' reads the old runs with SB-ECE on training batches)

  python wrn_ablation.py --dataset cifar10 --level 90 --beta 0.1
  python wrn_ablation.py --dataset cifar10 --level 90 --beta 0.1 --table posthoc

Missing cells are shown as "--" (e.g. recovery only, not yet run).
Mean +- std over seeds; best mean per column in bold in the LaTeX table.
Writes results/ablation_{arch}_{ds}_f{L}_{table}.tex/.csv
"""
import argparse
import csv
import json
import os
import statistics

ALL_METRICS = {  # key: (label, source, decimals)
    "nll": ("NLL", "test", 2), "ece": ("ECE", "test", 2), "adaece": ("AdaECE", "test", 2),
    "acc": ("Acc", "test", 2),
    "ts_ece": ("TS-ECE", "test_ts", 2), "ts_adaece": ("TS-AdaECE", "test_ts", 2),
    "ir_ece": ("IR-ECE", "ir", 2), "ir_adaece": ("IR-AdaECE", "ir", 2)}
TABLES = {"rq1": ["nll", "ece", "adaece", "acc"],
          "posthoc": ["ece", "adaece", "ts_ece", "ts_adaece", "ir_ece", "ir_adaece"]}


def load(p):
    with open(p) as f:
        return json.load(f)


def value(m, key, src):
    k = key[3:] if key[:3] in ("ts_", "ir_") else key
    if src == "test_ts":  # TS only from the post-hoc file (never the val-fitted TS of metrics.json)
        return (m.get("_posthoc") or {}).get("ts", {}).get(k)
    if src == "ir":
        return (m.get("_posthoc") or {}).get("ir", {}).get(k)
    return m.get(src, {}).get(k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cifar10")
    ap.add_argument("--level", type=int, required=True, help="FLOP level, e.g. 90")
    ap.add_argument("--beta", required=True, help="beta* at that level, as in the folder names, e.g. 0.1")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--table", default="rq1", choices=list(TABLES))
    ap.add_argument("--ft-root", default="runs/vit_ft")
    ap.add_argument("--ab-root", default="runs/vit_ablation")
    ap.add_argument("--suffix", default="_calval",
                    help="variant of the two cells with beta_rec > 0: _calval = SB-ECE on validation images "
                         "(current method); '' = old runs with SB-ECE on training batches")
    ap.add_argument("--with-ns", action="store_true", help="also show NS rows (ViT has no NS runs)")
    ap.add_argument("--arch", default="vit", help="only used in the output file name (wrn / resnet56)")
    ap.add_argument("--posthoc-fit", default="testcv", choices=["val", "testcv"])
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    ds, L, B = args.dataset, args.level, args.beta
    metrics = [(k, *ALL_METRICS[k]) for k in TABLES[args.table]]

    cells = [  # name, SB-ECE in selection, SB-ECE in recovery, folder pattern
        ("GD", False, False, f"{args.ft_root}/{ds}/gd_seed{{s}}/f{L}_brec0"),
        ("Selection only", True, False, f"{args.ab_root}/{ds}/selection_only_seed{{s}}/f{L}"),
        ("Recovery only", False, True, f"{args.ab_root}/{ds}/recovery_only_seed{{s}}/f{L}{args.suffix}"),
        ("Ours (both)", True, True, f"{args.ft_root}/{ds}/ours_b{B}_seed{{s}}/f{L}_brec{B}{args.suffix}"),
    ]
    if args.with_ns:  # NS has no loss-based score -> no calibration-aware selection (sel = None)
        cells += [
            ("NS", None, False, f"{args.ft_root}/{ds}/ns_seed{{s}}/f{L}_brec0"),
            ("NS + recovery", None, True, f"{args.ab_root}/{ds}/ns_recovery_seed{{s}}/f{L}{args.suffix}"),
        ]
    rows, missing = [], []
    for name, sel, rec, pat in cells:
        runs = []
        for s in args.seeds:
            d = pat.format(s=s)
            mj = os.path.join(d, "metrics.json")
            if not os.path.exists(mj):
                missing.append(d)
                continue
            m = load(mj)
            ph = os.path.join(d, "posthoc_testcv.json" if args.posthoc_fit == "testcv" else "posthoc.json")
            m["_posthoc"] = load(ph) if os.path.exists(ph) else None
            runs.append(m)
        row = {"cell": name, "sel": sel, "rec": rec, "n": len(runs)}
        for key, _, src, _ in metrics:
            vals = [v for v in (value(m, key, src) for m in runs) if v is not None]
            row[key] = statistics.mean(vals) if vals else None
            row[key + "_std"] = statistics.stdev(vals) if len(vals) > 1 else None
        rows.append(row)

    order_cells = ["GD", "Recovery only", "NS", "NS + recovery", "Selection only", "Ours (both)"]
    rows.sort(key=lambda r: order_cells.index(r["cell"]))
    block_start = {"NS", "Selection only"}  # separator before these rows

    # terminal
    w = 14
    print(f"Ablation {ds}, {L}% FLOPs reduction, beta* = {B}, seeds {args.seeds}")
    hdr = f"{'cell':>15} {'sel':>4} {'rec':>4} {'n':>2} | " + " ".join(f"{lab:>{w}}" for _, lab, _, _ in metrics)
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        cs = []
        for key, _, _, d in metrics:
            v, sd = r[key], r[key + "_std"]
            cs.append(f"{'--' if v is None else f'{v:.{d}f}' + (f'±{sd:.{d}f}' if sd is not None else ''):>{w}}")
        sel_s = "n/a" if r["sel"] is None else ("yes" if r["sel"] else "no")
        if r["cell"] in block_start:
            print()
        print(f"{r['cell']:>15} {sel_s:>4} {'yes' if r['rec'] else 'no':>4} {r['n']:>2} | "
              + " ".join(cs))
    print("sel / rec = SB-ECE used in pruning selection / in recovery fine-tuning")
    if missing:
        print(f"\nmissing ({len(missing)}):")
        for d in missing:
            print("  ", d)
    if args.table == "posthoc" and any(r[k] is None for r in rows if r["n"] for k in ("ir_ece",)):
        print(f"\nIR columns need posthoc_eval.py on these folders, e.g.:\n"
              f"  python posthoc_eval.py --root {args.ab_root}/{ds} --fit-on {args.posthoc_fit}")

    # files
    os.makedirs(args.out, exist_ok=True)
    base = os.path.join(args.out, f"ablation_{args.arch}_{ds}_f{L}_{args.table}")
    with open(base + ".csv", "w", newline="") as f:
        cw = csv.DictWriter(f, fieldnames=list(rows[0]))
        cw.writeheader()
        cw.writerows(rows)
    best = {}
    for key, _, _, d in metrics:
        vals = [round(r[key], d) for r in rows if r[key] is not None]
        if vals and key != "acc":  # bold only calibration metrics, never accuracy
            best[key] = min(vals)
    ck, cx = r"\checkmark", r"$\times$"
    names = {"GD": "GD", "Selection only": r"Ours w/o calib.\ recovery",
             "Recovery only": r"GD + calib.\ recovery", "Ours (both)": "Ours (full)",
             "NS": "NS", "NS + recovery": r"NS + calib.\ recovery"}
    order = [k for k in ("acc", "nll", "ece", "adaece", "ts_ece", "ts_adaece", "ir_ece", "ir_adaece")
             if k in {m[0] for m in metrics}]
    mt = {m[0]: m for m in metrics}
    head = {"acc": (r"Acc. $\uparrow$", r"(\%)"), "nll": (r"NLL $\downarrow$", ""),
            "ece": (r"ECE $\downarrow$", r"(\%)"), "adaece": (r"AdaECE $\downarrow$", r"(\%)"),
            "ts_ece": (r"TS-ECE $\downarrow$", r"(\%)"), "ts_adaece": (r"TS-AdaECE $\downarrow$", r"(\%)"),
            "ir_ece": (r"IR-ECE $\downarrow$", r"(\%)"), "ir_adaece": (r"IR-AdaECE $\downarrow$", r"(\%)")}
    if args.table == "posthoc":  # grouped header as in the RQ4 table: Uncalibrated | TS | IR
        tex = [r"\begin{tabular}{l c c cc cc cc}", r"\toprule",
               r"Configuration & Calib. & Calib. & \multicolumn{2}{c}{Uncalibrated} & \multicolumn{2}{c}{TS} "
               r"& \multicolumn{2}{c}{IR} \\",
               r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
               r" & selection & recovery & ECE & AdaECE & ECE & AdaECE & ECE & AdaECE \\", r"\midrule"]
    else:
        tex = [r"\begin{tabular}{l c c" + " c" * len(order) + "}", r"\toprule",
               r"Configuration & Calib. & Calib. & " + " & ".join(head[k][0] for k in order) + r" \\",
               r" & selection & recovery & " + " & ".join(head[k][1] for k in order) + r" \\", r"\midrule"]
    for r in rows:
        if r["cell"] in block_start and r is not rows[0]:
            tex.append(r"\midrule")
        cs = []
        for key in order:
            d = mt[key][3]
            v, sd = r[key], r[key + "_std"]
            if v is None:
                cs.append("--")
                continue
            c = f"{v:.{d}f}" + (rf"$\pm${sd:.{d}f}" if sd is not None else "")
            if best.get(key) == round(v, d):
                c = rf"\textbf{{{c}}}"
            cs.append(c)
        sel_c = "--" if r["sel"] is None else (ck if r["sel"] else cx)
        tex.append(f"{names[r['cell']]} & {sel_c} & {ck if r['rec'] else cx} & " + " & ".join(cs) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    with open(base + ".tex", "w") as f:
        f.write("\n".join(tex) + "\n")
    print(f"\nsaved {base}.csv and .tex")


if __name__ == "__main__":
    main()
