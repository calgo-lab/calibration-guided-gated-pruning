"""
RQ3: does the calibration term change WHICH channels are kept? Overlap of the retained channel
sets of two pruned models from the same dense model at the same FLOP target.

  python rq3_overlap.py --dataset cifar100 --seeds 0 1 2
  python rq3_overlap.py --dataset cifar10  --seeds 0 1 2 --control-seed 0
  python rq3_overlap.py --dataset cifar10  --seeds 0 1 2 --levels 50 --prune-root runs/vit_prune --arch vit   # ViT
  python rq3_overlap.py --dataset imagenet --seeds 0 --levels 30 --arch r50                                  # ImageNet

Pairs (same dense seed, same FLOP target):
  GD vs Ours        gd_seed{s}            vs ours_b{beta*}_seed{s}   (beta* per level, selection json)
  GD vs GD (order)  gd_seed{c}            vs gd_seed{c}_order100     (control: only the data order differs)
  GD vs NS          gd_seed{s}            vs ns_seed{s}              (reference: a different criterion)
  GD vs Ours b=...  gd_seed{c}            vs ours_b{0.1,0.5,1.0}_seed{c}  (beta dose-response, no extra runs)

Every pruned checkpoint stores, per prunable layer (unit), the ORIGINAL indices of the kept channels
(ck["units"], ck["orig_idx"]). All units are concatenated into one global set of channel IDs.
  overlap = |S1 n S2| / min(|S1|, |S2|)
  Kuncheva index, normalised by the largest possible overlap so that it also works when the two
  sets differ slightly in size (the methods are FLOP-matched, not channel-matched):
     K = (r - k1 k2 / C) / (min(k1, k2) - k1 k2 / C),   r = |S1 n S2|, C = all channels
  (identical to Kuncheva (2007) when k1 = k2)
  K = 1: identical, K = 0: chance level. Also the mean of K over the individual layers.
Only the pruned checkpoints are read (no training, no GPU).
Writes results/rq3_overlap_<arch>_<dataset>.tex / .json
"""
import argparse
import json
import os
import statistics

import numpy as np


def kuncheva(r, k1, k2, C):
    """Kuncheva consistency index, generalised to |S1| != |S2|: (r - E[r]) / (max r - E[r]) with
    E[r] = k1 k2 / C (chance) and max r = min(k1, k2). Equals Kuncheva (2007) when k1 = k2."""
    e = k1 * k2 / C
    den = min(k1, k2) - e
    return (r - e) / den if den > 0 else float("nan")


def compare(a, b):
    """a, b: {unit_key: (set of kept original indices, original size)} -> metrics."""
    keys = [k for k in a if k in b]
    r = k1 = k2 = C = 0
    per_layer = []
    for k in keys:
        sa, n = a[k]
        sb, _ = b[k]
        ri = len(sa & sb)
        r, k1, k2, C = r + ri, k1 + len(sa), k2 + len(sb), C + n
        if len(sa) < n or len(sb) < n:  # layers that were actually pruned
            per_layer.append(kuncheva(ri, len(sa), len(sb), n))
    per_layer = [x for x in per_layer if x == x]
    return {"overlap": r / min(k1, k2), "kuncheva": kuncheva(r, k1, k2, C),
            "kuncheva_layer_mean": float(np.mean(per_layer)) if per_layer else float("nan"),
            "kept_1": k1, "kept_2": k2, "total": C}


def unit_sizes(dense_ck):
    """Original size of every prunable unit, from the dense checkpoint's architecture."""
    sizes = {}
    for i, m in enumerate(dense_ck["mids"]):
        sizes[("mid", i)] = m
    if dense_ck.get("model") != "resnet":
        n_blocks = len(dense_ck["mids"])
        ins = dense_ck.get("ins")
        if ins is None:  # dense WRN without explicit input widths: block inputs = stage widths
            w = dense_ck["widen"]
            n = n_blocks // 3
            widths = [16, 16 * w, 32 * w, 64 * w]
            ins, prev = [], widths[0]
            for st in range(3):
                for _ in range(n):
                    ins.append(prev)
                    prev = widths[st + 1]
        for i, c in enumerate(ins):
            sizes[("in", i)] = c
        sizes[("fin", None)] = dense_ck.get("n_fin") or 64 * dense_ck["widen"]
    return sizes


VIT_SIZES = {"attn_in": 768, "mlp_in": 768, "mid": 3072, "fin": 768}   # ViT-B/16
VITL_SIZES = {"attn_in": 1024, "mlp_in": 1024, "mid": 4096, "fin": 1024}  # ViT-L/16 (24 blocks)
R50_BLOCKS = [3, 4, 6, 3]                                              # ResNet-50 bottlenecks per stage


def fixed_sizes(units):
    """Original unit sizes for ViT-B/16 and ResNet-50 (no dense checkpoint needed)."""
    kinds = {u[0] for u in units}
    if "attn_in" in kinds:
        depth = 1 + max(int(i) for k, i in units if i is not None)
        S = VITL_SIZES if depth == 24 else VIT_SIZES
        return {(k, None if i is None else int(i)): S[k] for k, i in units}
    if "c1" in kinds:
        widths = [64 * 2 ** st for st, n in enumerate(R50_BLOCKS) for _ in range(n)]
        return {(k, int(i)): widths[int(i)] for k, i in units}
    return None


def load_sets(path, cache):
    import torch
    ck = torch.load(path, map_location="cpu")
    sizes = fixed_sizes(ck["units"])
    if sizes is None:  # WRN / ResNet-56: from the dense checkpoint's architecture
        dpath = ck.get("dense")
        if dpath not in cache:
            cache[dpath] = unit_sizes(torch.load(dpath, map_location="cpu"))
        sizes = cache[dpath]
    out = {}
    for u, idx in zip(ck["units"], ck["orig_idx"]):
        key = (u[0], None if u[1] is None else int(u[1]))
        out[key] = (set(int(i) for i in idx), sizes[key])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cifar100")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--levels", type=int, nargs="+", default=[10, 30, 50, 70, 90])
    ap.add_argument("--control-seed", type=int, default=0, help="dense seed of the GD data-order control")
    ap.add_argument("--control-suffix", default="_order100")
    ap.add_argument("--prune-root", default="runs/prune")
    ap.add_argument("--with-ns", action="store_true", help="also compare GD with NS (left out by default)")
    ap.add_argument("--arch", default="wrn", help="only for the output file name")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    P = os.path.join(args.prune_root, args.dataset)
    sel = json.load(open(os.path.join(P, "beta_selection_seed0.json")))["levels"]
    cache, rows = {}, []

    def ckpt(name, L):
        p = os.path.join(P, name, f"pruned_flops{L:02d}.pt")
        return p if os.path.exists(p) else None

    for L in args.levels:
        b = f"{sel[str(L)]['beta']:.1f}"
        pairs = {"GD vs Ours": [(f"gd_seed{s}", f"ours_b{b}_seed{s}") for s in args.seeds],
                 "GD vs GD (data order)": [(f"gd_seed{args.control_seed}",
                                            f"gd_seed{args.control_seed}{args.control_suffix}")],
                 }
        if args.with_ns:
            pairs["GD vs NS"] = [(f"gd_seed{s}", f"ns_seed{s}") for s in args.seeds]
        # beta dose-response on the selection seed (all three betas were pruned there for the selection)
        for bb in ("0.1", "0.5", "1.0"):
            pairs[f"GD vs Ours b={bb} (seed {args.control_seed})"] = [
                (f"gd_seed{args.control_seed}", f"ours_b{bb}_seed{args.control_seed}")]
        for name, plist in pairs.items():
            res = []
            for a, bb in plist:
                pa, pb = ckpt(a, L), ckpt(bb, L)
                if not pa or not pb:
                    print(f"  missing for {name} at {L}%: {a if not pa else bb}")
                    continue
                res.append(compare(load_sets(pa, cache), load_sets(pb, cache)))
            if not res:
                continue
            row = {"level": L, "pair": name, "n": len(res)}
            for k in ("overlap", "kuncheva", "kuncheva_layer_mean"):
                v = [r[k] for r in res]
                row[k] = statistics.mean(v)
                row[k + "_std"] = statistics.stdev(v) if len(v) > 1 else None
            rows.append(row)

    fmt = lambda v, sd: f"{v:.3f}" + (f"±{sd:.3f}" if sd is not None else "")
    print(f"\nRQ3 {args.arch} {args.dataset}: agreement of the retained channel sets (same dense model, same FLOP target)")
    print(f"{'lvl':>4} {'pair':>30} {'n':>2} | {'overlap':>13} {'Kuncheva':>13} {'K (layer mean)':>15}")
    prev = None
    for r in rows:
        if prev is not None and r["level"] != prev:
            print()
        prev = r["level"]
        print(f"{r['level']:3d}% {r['pair']:>30} {r['n']:>2} | {fmt(r['overlap'], r['overlap_std']):>13} "
              f"{fmt(r['kuncheva'], r['kuncheva_std']):>13} {fmt(r['kuncheva_layer_mean'], r['kuncheva_layer_mean_std']):>15}")
    print("\nK = 1 identical selection, K = 0 chance level. The calibration term changes the selection "
          "if GD vs Ours is clearly below GD vs GD (data order), and if K falls as beta grows (dose-response).")

    os.makedirs(args.out, exist_ok=True)
    base = os.path.join(args.out, f"rq3_overlap_{args.arch}_{args.dataset}")
    with open(base + ".json", "w") as f:
        json.dump(rows, f, indent=2)
    tex = [r"\begin{tabular}{c l c c}", r"\toprule",
           r"FLOP Red. (\%) & Pair & Overlap & Kuncheva $K$ \\", r"\midrule"]
    prev = None
    for r in rows:
        if prev is not None and r["level"] != prev:
            tex.append(r"\midrule")
        lvl = "" if r["level"] == prev else str(r["level"])
        prev = r["level"]
        c = lambda v, sd: f"{v:.2f}" + (rf"$\pm${sd:.2f}" if sd is not None else "")
        tex.append(f"{lvl} & {r['pair']} & {c(r['overlap'], r['overlap_std'])} & "
                   f"{c(r['kuncheva'], r['kuncheva_std'])} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    with open(base + ".tex", "w") as f:
        f.write("\n".join(tex) + "\n")
    print(f"saved {base}.tex and .json")


if __name__ == "__main__":
    main()
