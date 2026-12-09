"""
Save test-set logits and labels of fine-tuned runs (and dense checkpoints) as logits.npz,
for the significance test in sig_test.py. Uses the same model building and data loading
as posthoc_eval.py, so put this file next to posthoc_eval.py in each code folder.

  # all runs of one setting at the operating point (folder names contain f<level>_)
  python dump_logits.py --root runs/ft/cifar10 --level 50
  python dump_logits.py --root runs/vit_ft/cifar10 --level 50       # ViT (detected from the path)

Writes <run>/logits.npz with arrays "logits" (N x K, float32) and "labels" (N,).
Runs that already have it are skipped unless --force is given.
"""
import argparse
import glob
import os

import numpy as np
import torch

from common import collect_logits, set_seed
from posthoc_eval import make_loaders


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="e.g. runs/ft/cifar10")
    ap.add_argument("--level", type=int, default=None, help="only runs at this FLOP level (folder f<level>_...)")
    ap.add_argument("--runs", nargs="*", default=None, help="explicit run folders instead of --root/--level")
    ap.add_argument("--data", default="./data")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    kind = "vit" if "vit" in args.root else "cnn"
    if kind == "vit":
        from vit import build_vit as build
    else:
        from common import build_wrn as build   # same builder posthoc_eval.py uses
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.runs:
        runs = args.runs
    else:
        pat = f"f{args.level}_*" if args.level is not None else "*"
        runs = sorted(glob.glob(os.path.join(args.root, "*", pat)))
    runs = [r for r in runs if os.path.isfile(os.path.join(r, "finetuned.pt"))]
    if not runs:
        raise SystemExit("no runs with finetuned.pt found")

    cache = {}
    for i, r in enumerate(runs, 1):
        out = os.path.join(r, "logits.npz")
        if os.path.exists(out) and not args.force:
            print(f"[{i}/{len(runs)}] {r}: exists -> skip", flush=True)
            continue
        ck = torch.load(os.path.join(r, "finetuned.pt"), map_location="cpu")
        _, test, split_seed = make_loaders("vit" if kind == "vit" else "wrn", ck, args, cache)
        set_seed(split_seed)
        model = build(ck).to(device)
        lt, yt = collect_logits(model, test, device)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        np.savez_compressed(out, logits=lt.float().numpy(), labels=yt.numpy())
        acc = (lt.argmax(1) == yt).float().mean().item() * 100
        print(f"[{i}/{len(runs)}] {r}: saved ({len(yt)} images, acc {acc:.2f}%)", flush=True)


if __name__ == "__main__":
    main()