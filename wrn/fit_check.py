"""
Does a model fit its training data (almost) perfectly? Then a calibration loss computed on
TRAINING batches (SB-ECE) pushes it towards high confidence, which shows up as
overconfidence on the test set. This script measures, for the dense model, GD and ours at
one FLOP level: accuracy, mean confidence, ECE and NLL on training images (no augmentation,
the images the model was trained on) and on the test set. No training.

  python fit_check.py --dataset cifar100 --level 50              # WRN folder
  python fit_check.py --dataset cifar100 --level 50 --vit        # ViT folder
  python fit_check.py --ckpts runs/ft/cifar100/gd_seed0/f50_brec0/finetuned.pt ...   # any models

Reading it: train acc ~100% with train confidence ~100% = the model interpolates its
training data; "test overconf." = mean test confidence - test accuracy (in pp).
"""
import argparse
import json
import os

import torch
from torch.utils.data import DataLoader, Subset

from common import collect_logits, calibration_metrics, set_seed


def preset(args):
    s, ds, t = args.seed, args.dataset, args.level
    if args.vit:
        sel = json.load(open(f"runs/vit_prune/{ds}/beta_selection_seed0.json"))["levels"]
        b = f"{sel[str(t)]['beta']:.1f}"
        return [("dense", f"runs/vit_dense/{ds}_vit-base_seed{s}.pt"),
                (f"GD {t}%", f"runs/vit_ft/{ds}/gd_seed{s}/f{t}_brec0/finetuned.pt"),
                (f"ours {t}% (b={b})", f"runs/vit_ft/{ds}/ours_b{b}_seed{s}/f{t}_brec{b}/finetuned.pt")]
    sel = json.load(open(f"runs/prune/{ds}/beta_selection_seed0.json"))["levels"]
    b = f"{sel[str(t)]['beta']:.1f}"
    tag = "resnet56" if os.path.exists(f"runs/dense/{ds}_resnet56_seed{s}.pt") else "wrn28-10"
    return [("dense", f"runs/dense/{ds}_{tag}_seed{s}.pt"),
            (f"GD {t}%", f"runs/ft/{ds}/gd_seed{s}/f{t}_brec0/finetuned.pt"),
            (f"NS {t}%", f"runs/ft/{ds}/ns_seed{s}/f{t}_brec0/finetuned.pt"),
            (f"ours {t}% (b={b})", f"runs/ft/{ds}/ours_b{b}_seed{s}/f{t}_brec{b}/finetuned.pt")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cifar100", choices=["cifar10", "cifar100"])
    ap.add_argument("--level", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--vit", action="store_true", help="run in the ViT folder")
    ap.add_argument("--ckpts", nargs="*", default=None, help="explicit checkpoints instead of the preset")
    ap.add_argument("--n-train", type=int, default=10000, help="training images evaluated (random, fixed)")
    ap.add_argument("--data", default="./data")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    if args.vit:
        from vit import build_vit as build, get_vit_loaders as get
    else:
        from common import build_wrn as build, get_loaders as get
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = [(os.path.basename(os.path.dirname(p)) or p, p) for p in args.ckpts] if args.ckpts else preset(args)

    loaders = {}
    print(f"{'model':>22} | {'train acc':>9} {'conf':>6} {'ECE':>6} {'NLL':>6} | {'test acc':>8} {'conf':>6} "
          f"{'ECE':>6} {'NLL':>6} | {'test overconf.':>14}")
    print("-" * 112)
    for name, path in models:
        if not os.path.exists(path):
            print(f"{name:>22} | missing: {path}")
            continue
        ck = torch.load(path, map_location="cpu")
        ds = ck.get("dataset", args.dataset)
        split_seed = ck.get("dense_seed", ck.get("seed", 0))
        key = (ds, split_seed)
        if key not in loaders:
            tr, val, test = get(ds, args.data, split_seed, 256, num_workers=args.workers,
                                source=ck.get("source", "hf"))
            plain = val.dataset.dataset                     # training images, test-time transform
            idx = tr.dataset.indices                        # the images used for training
            g = torch.Generator().manual_seed(0)
            pick = [idx[i] for i in torch.randperm(len(idx), generator=g)[:args.n_train].tolist()]
            loaders[key] = (DataLoader(Subset(plain, pick), batch_size=256, num_workers=args.workers), test)
        tr_plain, test = loaders[key]
        set_seed(split_seed)
        model = build(ck).to(device)
        row = []
        for loader in (tr_plain, test):
            lg, y = collect_logits(model, loader, device)
            m = calibration_metrics(lg, y)
            conf = 100 * torch.softmax(lg.float(), 1).max(1).values.mean().item()
            row.append((m["acc"], conf, m["ece"], m["nll"]))
        del model
        torch.cuda.empty_cache()
        (a, c, e, n), (ta, tc, te, tn) = row
        print(f"{name:>22} | {a:9.2f} {c:6.2f} {e:6.2f} {n:6.3f} | {ta:8.2f} {tc:6.2f} {te:6.2f} {tn:6.3f} | "
              f"{tc - ta:+13.2f}")
    print("\ntrain = training images without augmentation; conf = mean top-1 confidence (%); "
          "test overconf. = test conf - test acc (pp)")


if __name__ == "__main__":
    main()
