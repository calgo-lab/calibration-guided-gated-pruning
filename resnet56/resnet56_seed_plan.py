"""
Prints the commands for OUR METHOD on additional WRN seeds, based on the beta* chosen on
seed 0 (<prune-dir>/beta_selection_seed0.json). Nothing is run: copy the blocks into
terminals / pods. Every command skips finished work and resumes after interruptions.
(Dense, GD and NS for these seeds are separate and already exist.)

  python resnet56_seed_plan.py --prune-dir runs/prune/cifar10  --seeds 1 2
  python resnet56_seed_plan.py --prune-dir runs/prune/cifar100 --seeds 2

Per seed:
  a. pruning with each beta that was chosen at some level, only up to the highest level
     it is needed for (a beta chosen only at 10% stops at 10%)
  b. fine-tuning per level with beta_sel = beta_rec = beta*
"""
import argparse
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prune-dir", default="runs/prune/cifar10")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--levels", type=int, nargs="+", default=[10, 30, 50, 70, 90])
    ap.add_argument("--data", default="./data")
    ap.add_argument("--dense-tag", default="wrn28-10", help="resnet56 for the ResNet-56 pipeline")
    args = ap.parse_args()

    ds = os.path.basename(os.path.normpath(args.prune_dir))
    ft_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.normpath(args.prune_dir))), "ft", ds)
    sel = json.load(open(os.path.join(args.prune_dir, "beta_selection_seed0.json")))["levels"]
    missing = [c for c in args.levels if str(c) not in sel]
    if missing:
        raise SystemExit(f"no beta* for levels {missing}")
    prov = [c for c in args.levels if "PROVISIONAL" in sel[str(c)].get("note", "")]
    if prov:
        raise SystemExit(f"selection still provisional at {prov}% -> rerun resnet56_select_from_ckpts.py first")
    beta = {c: f"{sel[str(c)]['beta']:.1f}" for c in args.levels}
    needed = {}
    for c, b in beta.items():
        needed[b] = max(needed.get(b, 0), c)
    print("# beta* per level (seed 0):", ", ".join(f"{c}%: {b}" for c, b in beta.items()))
    print("# pruning runs per seed:", ", ".join(f"beta {b} up to {m}%" for b, m in sorted(needed.items())))

    for s in args.seeds:
        d = f"runs/dense/{ds}_{args.dense_tag}_seed{s}.pt"
        print(f"\n# ================= {ds}, seed {s} =================")
        print("# a. pruning (only the chosen betas, only as far as needed)")
        for b, m in sorted(needed.items()):
            ts = " ".join(f"0.{c // 10}" for c in args.levels if c <= m)
            print(f"python gd_prune.py --dense {d} --data {args.data} --out {args.prune_dir}/ours_b{b}_seed{s} "
                  f"--beta-sel {b} --prune-frac 0.01 --targets {ts}")
        print("# b. fine-tuning (beta_sel = beta_rec = beta* per level), after its pruning run")
        for c in args.levels:
            b = beta[c]
            print(f"python finetune.py --ckpt {args.prune_dir}/ours_b{b}_seed{s}/pruned_flops{c:02d}.pt "
                  f"--data {args.data} --beta-rec {b} --out {ft_dir}/ours_b{b}_seed{s}/f{c}_brec{b}")


if __name__ == "__main__":
    main()
