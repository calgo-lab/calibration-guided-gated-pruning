"""
Prints the commands for additional ViT seeds, based on the beta* chosen on seed 0
(runs/vit_prune/cifar10/beta_selection_seed0.json). Nothing is run: copy the blocks into
terminals / pods. Every command skips finished work and resumes after interruptions.

  python vit_seed_plan.py --seeds 1 2

Per seed:
  1. dense model (same recipe as seed 0)
  2. GD: pruning to 80% + fine-tuning (cross-entropy) at all levels  -> the baseline
  3. ours: pruning with each beta that was chosen somewhere, only up to the highest level
     it is needed for; fine-tuning per level with beta_sel = beta_rec = beta*
"""
import argparse
import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--selection", default="runs/vit_prune/cifar10/beta_selection_seed0.json")
    ap.add_argument("--levels", type=int, nargs="+", default=[10, 30, 50, 70, 80])
    ap.add_argument("--data", default="./data")
    args = ap.parse_args()

    sel = json.load(open(args.selection))["levels"]
    missing = [c for c in args.levels if str(c) not in sel]
    if missing:
        raise SystemExit(f"no beta* for levels {missing} in {args.selection}")
    beta = {c: f"{sel[str(c)]['beta']:.1f}" for c in args.levels}
    needed = {}
    for c, b in beta.items():
        needed[b] = max(needed.get(b, 0), c)
    print("# beta* per level (seed 0):", ", ".join(f"{c}%: {b}" for c, b in beta.items()))
    print("# ours is pruned with:", ", ".join(f"beta {b} up to {m}%" for b, m in sorted(needed.items())))
    all_t = " ".join(f"0.{c // 10}" for c in args.levels)

    for s in args.seeds:
        d = f"runs/vit_dense/cifar10_vit-base_seed{s}.pt"
        print(f"\n# ================= seed {s} =================")
        print(f"# 1. dense")
        print(f"python vit_train_dense.py --arch base --dataset cifar10 --data {args.data} --seed {s}")
        print(f"# 2a. GD pruning (all levels)")
        print(f"python vit_gd_prune.py --dense {d} --data {args.data} --out runs/vit_prune/cifar10/gd_seed{s} "
              f"--prune-frac 0.01 --targets {all_t}")
        print(f"# 2b. GD fine-tuning (cross-entropy)")
        print(f"for t in {' '.join(map(str, args.levels))}; do python vit_finetune.py --ckpt "
              f"runs/vit_prune/cifar10/gd_seed{s}/pruned_flops$t.pt --data {args.data} "
              f"--out runs/vit_ft/cifar10/gd_seed{s}/f${{t}}_brec0; done")
        print(f"# 3a. ours pruning (only the chosen betas, only as far as needed)")
        for b, m in sorted(needed.items()):
            ts = " ".join(f"0.{c // 10}" for c in args.levels if c <= m)
            print(f"python vit_gd_prune.py --dense {d} --data {args.data} --out "
                  f"runs/vit_prune/cifar10/ours_b{b}_seed{s} --beta-sel {b} --prune-frac 0.01 --targets {ts}")
        print(f"# 3b. ours fine-tuning (beta_sel = beta_rec = beta* per level)")
        for c in args.levels:
            b = beta[c]
            print(f"python vit_finetune.py --ckpt runs/vit_prune/cifar10/ours_b{b}_seed{s}/pruned_flops{c:02d}.pt "
                  f"--data {args.data} --beta-rec {b} --out runs/vit_ft/cifar10/ours_b{b}_seed{s}/f{c}_brec{b}")


if __name__ == "__main__":
    main()
