"""
Collect every fine-tuned result (metrics.json) into one CSV per method,
plus a summary with mean and std over seeds.

Run from a project folder, e.g.
    cd /workspace/3rd_GD/CIFAR-10_WRN && python ../collect_results.py --dataset cifar10
    cd /workspace/3rd_GD/CIFAR-100_WRN && python ../collect_results.py --dataset cifar100
    cd /workspace/3rd_GD/ViT && python ../collect_results.py --dataset cifar10 --ft runs/vit_ft --dense runs/vit_dense

Reads   <ft>/<dataset>/<method>_seed<s>/f<target>_brec<beta_rec>/metrics.json
        <dense>/<dataset>_*_seed<s>_metrics.json   (the shared 0% row, added to every method)
Writes  results/<dataset>_gd.csv, _ns.csv, _ours.csv     one row per run (seed x target x beta)
        results/<dataset>_summary.csv                    mean / std / n over seeds
Read-only on runs/; never changes a result.
"""
import argparse
import csv
import glob
import json
import os
import re
import statistics

METRICS = ["acc", "nll", "ece", "adaece", "brier"]
TS_METRICS = ["nll", "ece", "adaece", "brier"]


def flat(m):
    row = {}
    for split in ("val", "test"):
        for k in METRICS:
            row[f"{split}_{k}"] = m.get(split, {}).get(k)
    for k in TS_METRICS:
        row[f"test_ts_{k}"] = m.get("test_ts", {}).get(k)
    row["temperature"] = m.get("temperature")
    row["macs"] = m.get("macs")
    row["params"] = m.get("params")
    for lat in m.get("latency") or []:
        row[f"latency_ms_bs{lat['batch_size']}"] = lat.get("ms_per_batch")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["cifar10", "cifar100", "imagenet"])
    ap.add_argument("--ft", default="runs/ft")
    ap.add_argument("--dense", default="runs/dense")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    dense = {}
    for p in glob.glob(os.path.join(args.dense, f"{args.dataset}_*_seed*_metrics.json")):
        s = int(re.search(r"_seed(\d+)_metrics", p).group(1))
        with open(p) as f:
            dense[s] = json.load(f)

    rows, missing = [], []
    pat = re.compile(r"^(gd|ns|ours_b([\d.]+))_seed(\d+)$")
    for run in sorted(glob.glob(os.path.join(args.ft, args.dataset, "*"))):
        mt = pat.match(os.path.basename(run))
        if not mt:
            continue
        method = "ours" if mt.group(1).startswith("ours") else mt.group(1)
        beta_sel = float(mt.group(2)) if mt.group(2) else 0.0
        seed = int(mt.group(3))
        for ft in sorted(glob.glob(os.path.join(run, "f*_brec*"))):
            mf = re.match(r"^f(\d+)_brec([\d.]+)$", os.path.basename(ft))
            if not mf:
                continue
            path = os.path.join(ft, "metrics.json")
            if not os.path.exists(path):
                missing.append(ft)
                continue
            with open(path) as f:
                m = json.load(f)
            dm = dense.get(seed, {}).get("macs") or m.get("dense_macs")
            red = m.get("flops_reduction")
            if red is None and dm and m.get("macs"):
                red = 1 - m["macs"] / dm
            rows.append({"method": method, "beta_sel": beta_sel, "beta_rec": float(mf.group(2)),
                         "seed": seed, "target": int(mf.group(1)),
                         "flops_reduction": None if red is None else 100 * red,
                         **flat(m)})

    # the shared dense model = 0% row of every method (identical by construction)
    for seed, m in dense.items():
        for method in sorted({r["method"] for r in rows}) or ["gd", "ns", "ours"]:
            rows.append({"method": method, "beta_sel": 0.0, "beta_rec": 0.0, "seed": seed,
                         "target": 0, "flops_reduction": 0.0, **flat(m)})

    if not rows:
        print("no results found")
        return
    os.makedirs(args.out, exist_ok=True)
    cols = ["method", "beta_sel", "beta_rec", "seed", "target", "flops_reduction"]
    cols += [k for k in rows[0] if k not in cols]
    for r in rows:
        cols += [k for k in r if k not in cols]
    key = lambda r: (r["beta_sel"], r["beta_rec"], r["target"], r["seed"])

    for method in ("gd", "ns", "ours"):
        sel = sorted((r for r in rows if r["method"] == method), key=key)
        if not sel:
            continue
        path = os.path.join(args.out, f"{args.dataset}_{method}.csv")
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(sel)
        print(f"{path}: {len(sel)} rows, seeds {sorted({r['seed'] for r in sel})}")

    # summary: mean / std over seeds
    groups = {}
    for r in rows:
        groups.setdefault((r["method"], r["beta_sel"], r["beta_rec"], r["target"]), []).append(r)
    num = [c for c in cols if c not in ("method", "beta_sel", "beta_rec", "seed", "target")]
    scols = ["method", "beta_sel", "beta_rec", "target", "n_seeds"]
    for c in num:
        scols += [f"{c}_mean", f"{c}_std"]
    path = os.path.join(args.out, f"{args.dataset}_summary.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=scols)
        w.writeheader()
        for k in sorted(groups):
            g = groups[k]
            out = dict(zip(["method", "beta_sel", "beta_rec", "target"], k), n_seeds=len(g))
            for c in num:
                v = [r[c] for r in g if r.get(c) is not None]
                out[f"{c}_mean"] = statistics.mean(v) if v else None
                out[f"{c}_std"] = statistics.stdev(v) if len(v) > 1 else None
            w.writerow(out)
    print(f"{path}: {len(groups)} rows (mean/std over seeds)")
    if missing:
        print(f"\nnot finished yet ({len(missing)}): no metrics.json in")
        for m in missing:
            print("  ", m)


if __name__ == "__main__":
    main()
