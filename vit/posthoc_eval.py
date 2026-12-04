"""
Post-hoc recalibration of finished fine-tuned runs: temperature scaling (TS) and isotonic
regression (IR), both fitted on the VALIDATION split and evaluated on the TEST set.
No training: each run's finetuned.pt is loaded and evaluated once. Works for WRN and ViT.

  python posthoc_eval.py --root runs/ft/cifar10          # WRN, all runs in that folder
  python posthoc_eval.py --root runs/ft/cifar100
  python posthoc_eval.py --root runs/vit_ft/cifar10      # ViT (detected from the path)
  python posthoc_eval.py --dense runs/dense/cifar10_wrn28-10_seed*.pt   # the dense models (0% row)

Writes <run>/posthoc.json (dense models: <checkpoint>_posthoc.json next to the .pt)  {"raw": ..., "ts": ..., "ir": ..., "temperature": T}
with acc / nll / ece / adaece / brier for each. Runs that already have it are skipped.

--fit-on testcv (recommended when our runs used the validation set for SB-ECE): TS and IR are
fitted on one half of the TEST set and evaluated on the other half, then the halves are swapped
and the calibrated predictions pooled (2-fold cross-fitting, fixed split, identical for every
method). No method has seen test images in training, so all methods are treated alike.
Output: posthoc_testcv.json (dense: <checkpoint>_posthoc_testcv.json).

Isotonic regression (multi-class, as in Guo et al. 2017 / Zadrozny & Elkan 2002):
one-vs-rest -- for every class k, a monotone map from p_k to P(y = k) is fitted on the
validation set; the K mapped values are then renormalised to sum to 1. Probabilities are
floored at 1e-12 before renormalising so that NLL stays finite. Unlike TS, IR can change
the predicted class, so accuracy after IR may differ slightly from the raw accuracy.
"""
import argparse
import glob
import json
import os

import numpy as np
import torch

from common import collect_logits, calibration_metrics, fit_temperature, set_seed

EPS = 1e-12


def isotonic_ovr(p_val, y_val, p_test):
    from sklearn.isotonic import IsotonicRegression
    out = np.empty_like(p_test, dtype=np.float64)
    for k in range(p_val.shape[1]):
        ir = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        ir.fit(p_val[:, k], (y_val == k).astype(np.float64))
        out[:, k] = ir.predict(p_test[:, k])
    out = np.clip(out, EPS, None)
    return out / out.sum(1, keepdims=True)


def metrics_from_probs(p, y):
    # calibration_metrics applies softmax; softmax(log p) = p for a normalised p
    return calibration_metrics(torch.log(torch.as_tensor(p, dtype=torch.float32)), y)


def make_loaders(kind, ck, args, cache):
    dataset = ck.get("dataset", "cifar10")
    split_seed = ck.get("dense_seed", ck.get("seed", 0))
    half = ck.get("val_split") == "sel_half"  # --cal-val-half run: fit TS / IR on the selection half only
    key = (kind, dataset, split_seed, half)
    if key not in cache:
        if kind == "vit":
            from vit import get_vit_loaders
            _, val, test = get_vit_loaders(dataset, args.data, split_seed, args.batch_size,
                                           num_workers=args.workers, source=ck.get("source", "hf"))
        else:
            from common import get_loaders
            _, val, test = get_loaders(dataset, args.data, split_seed, args.batch_size,
                                       num_workers=args.workers, source=ck.get("source", "hf"))
        if half:
            from torch.utils.data import DataLoader
            from common import split_val
            val = DataLoader(split_val(val.dataset, split_seed)[1], batch_size=val.batch_size,
                             shuffle=False, num_workers=args.workers)
        cache[key] = (val, test, split_seed)
    return cache[key]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None, help="e.g. runs/ft/cifar10 or runs/vit_ft/cifar10")
    ap.add_argument("--dense", nargs="*", default=None, help="dense checkpoints (.pt) to evaluate as well")
    ap.add_argument("--runs", nargs="*", default=None, help="specific run folders (default: all under --root)")
    ap.add_argument("--data", default="./data")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--fit-on", default="val", choices=["val", "testcv"],
                    help="val: fit TS/IR on validation | testcv: 2-fold cross-fitting on the test set")
    ap.add_argument("--cv-seed", type=int, default=12345, help="fixed test split for --fit-on testcv")
    args = ap.parse_args()
    if not args.root and not args.dense:
        ap.error("give --root and/or --dense")
    kind = "vit" if any("vit" in p for p in [args.root or ""] + (args.dense or [])) else "wrn"
    if kind == "vit":
        from vit import build_vit as build
    else:
        from common import build_wrn as build
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = {}
    if args.runs is not None:
        runs = args.runs
    elif args.root:
        runs = sorted(glob.glob(os.path.join(args.root, "*", "*")))
    else:
        runs = []
    # (checkpoint, output) pairs: fine-tuned runs, then dense checkpoints
    sfx = "_testcv" if args.fit_on == "testcv" else ""
    todo = [(os.path.join(r, "finetuned.pt"), os.path.join(r, f"posthoc{sfx}.json"), r) for r in runs if os.path.isdir(r)]
    todo += [(p, os.path.splitext(p)[0] + f"_posthoc{sfx}.json", p) for p in (args.dense or []) if p.endswith(".pt")]
    for i, (ckp, out, r) in enumerate(todo, 1):
        if os.path.exists(out) and not args.force:
            print(f"[{i}/{len(todo)}] {r}: already done -> skipping", flush=True)
            continue
        if not os.path.exists(ckp):
            print(f"[{i}/{len(todo)}] {r}: no finetuned.pt -> cannot evaluate", flush=True)
            continue
        try:
            ck = torch.load(ckp, map_location="cpu")
        except Exception as e:
            print(f"[{i}/{len(todo)}] {r}: cannot read the checkpoint ({type(e).__name__}) -> skipped", flush=True)
            continue
        val, test, split_seed = make_loaders(kind, ck, args, cache)
        set_seed(split_seed)
        model = build(ck).to(device)
        lt, yt = collect_logits(model, test, device)
        lv = yv = None
        if args.fit_on == "val":
            lv, yv = collect_logits(model, val, device)
        del model
        torch.cuda.empty_cache()
        pt = torch.softmax(lt.float(), 1).numpy()
        if args.fit_on == "val":
            t = fit_temperature(lv, yv)
            pv = torch.softmax(lv.float(), 1).numpy()
            res = {"raw": calibration_metrics(lt, yt), "ts": calibration_metrics(lt / t, yt),
                   "ir": metrics_from_probs(isotonic_ovr(pv, yv.numpy(), pt), yt),
                   "temperature": t, "n_val": int(len(yv)), "n_test": int(len(yt)), "fit_on": "val",
                   "ir_method": "one-vs-rest isotonic, renormalised, floor 1e-12"}
        else:  # 2-fold cross-fitting on the test set
            n = len(yt)
            perm = np.random.default_rng(args.cv_seed).permutation(n)
            folds = [perm[: n // 2], perm[n // 2:]]
            p_ts = np.empty_like(pt, dtype=np.float64)
            p_ir = np.empty_like(pt, dtype=np.float64)
            temps = []
            for a, b in ((0, 1), (1, 0)):
                fi, ev = torch.as_tensor(folds[a]), torch.as_tensor(folds[b])
                t = fit_temperature(lt[fi], yt[fi])
                temps.append(t)
                p_ts[folds[b]] = torch.softmax(lt[ev].float() / t, 1).numpy()
                p_ir[folds[b]] = isotonic_ovr(pt[folds[a]], yt[fi].numpy(), pt[folds[b]])
            res = {"raw": calibration_metrics(lt, yt), "ts": metrics_from_probs(p_ts, yt),
                   "ir": metrics_from_probs(p_ir, yt), "temperature": temps,
                   "n_test": int(len(yt)), "fit_on": "testcv (2-fold, seed %d)" % args.cv_seed,
                   "ir_method": "one-vs-rest isotonic, renormalised, floor 1e-12"}
        tmp = out + ".tmp"
        with open(tmp, "w") as f:
            json.dump(res, f, indent=2)
        os.replace(tmp, out)
        print(f"[{i}/{len(todo)}] {r}: ECE raw {res['raw']['ece']:.2f} | TS {res['ts']['ece']:.2f} | "
              f"IR {res['ir']['ece']:.2f}", flush=True)


if __name__ == "__main__":
    main()
