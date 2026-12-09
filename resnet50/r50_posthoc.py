"""
RQ4 for ResNet-50 / ImageNet: temperature scaling (TS) and isotonic regression (IR), fitted by
2-fold cross-fitting on the TEST set (fit on one half, evaluate on the other, swap, pool), with
the same fixed split for every model -- identical to posthoc_eval.py --fit-on testcv on CIFAR.

Each fine-tuned model is evaluated once more on the 50,000 test images (the per-image files
have no logits, TS needs them). ~10 min per model on a free GPU.

  python r50_posthoc.py                       # dense + GD / NS / ours at 30, 50, 70 %
  python r50_posthoc.py --levels 30           # only the operating point (dense + 3 runs)

Writes <run>/posthoc_testcv.json + posthoc_testcv_samples.npz (per-image confidence / correctness
raw, after TS, after IR; for r50_posthoc_bootstrap.py; dense: runs/dense/imagenet_r50_posthoc_testcv*) and prints
a table: ECE (raw) | TS-ECE | TS-AdaECE | IR-ECE | IR-AdaECE. Finished models are skipped.
"""
import argparse
import json
import os

import numpy as np
import torch

from common import collect_logits, calibration_metrics, fit_temperature, save_json
from r50 import get_imagenet_loaders, build_r50

EPS = 1e-12


def isotonic_ovr(p_fit, y_fit, p_eval):
    from sklearn.isotonic import IsotonicRegression
    out = np.empty_like(p_eval, dtype=np.float64)
    for k in range(p_fit.shape[1]):
        ir = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        ir.fit(p_fit[:, k], (y_fit == k).astype(np.float64))
        out[:, k] = ir.predict(p_eval[:, k])
    out = np.clip(out, EPS, None)
    return out / out.sum(1, keepdims=True)


def metrics_from_probs(p, y):
    return calibration_metrics(torch.log(torch.as_tensor(p, dtype=torch.float32)), y)


def crossfit(lt, yt, seed):
    n = len(yt)
    perm = np.random.default_rng(seed).permutation(n)
    folds = [perm[: n // 2], perm[n // 2:]]
    pt = torch.softmax(lt.float(), 1).numpy()
    p_ts = np.empty_like(pt, dtype=np.float64)
    p_ir = np.empty_like(pt, dtype=np.float64)
    temps = []
    for a, b in ((0, 1), (1, 0)):
        fa, fb = torch.as_tensor(folds[a]), torch.as_tensor(folds[b])
        t = fit_temperature(lt[fa].float(), yt[fa])
        temps.append(t)
        p_ts[folds[b]] = torch.softmax(lt[fb].float() / t, 1).numpy()
        p_ir[folds[b]] = isotonic_ovr(pt[folds[a]], yt[fa].numpy(), pt[folds[b]])
    def conf_corr(p):
        return p.max(1).astype(np.float32), (p.argmax(1) == yt.numpy())
    samples = {"labels": yt.numpy().astype(np.int16)}
    for tag, p in (("raw", pt), ("ts", p_ts), ("ir", p_ir)):
        samples[f"conf_{tag}"], samples[f"correct_{tag}"] = conf_corr(p)
    crossfit.samples = samples  # per-image results for the bootstrap (r50_posthoc_bootstrap.py)
    return {"raw": calibration_metrics(lt.float(), yt), "ts": metrics_from_probs(p_ts, yt),
            "ir": metrics_from_probs(p_ir, yt), "temperature": temps, "n_test": int(n),
            "fit_on": f"testcv (2-fold, seed {seed})",
            "ir_method": "one-vs-rest isotonic, renormalised, floor 1e-12"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="./data/imagenet256")
    ap.add_argument("--levels", type=int, nargs="+", default=[30, 50, 70])
    ap.add_argument("--dense", default="runs/dense/imagenet_r50.pt")
    ap.add_argument("--selection", default="runs/prune/imagenet/beta_selection_seed0.json")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cv-seed", type=int, default=12345)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    F = "runs/ft/imagenet"
    sel = json.load(open(args.selection))["levels"]
    todo = [("Dense", 0, args.dense, os.path.splitext(args.dense)[0] + "_posthoc_testcv.json")]
    for L in args.levels:
        b = f"{sel[str(L)]['beta']:.1f}"
        for m, d in [("NS", f"ns_seed0/f{L}_brec0"), ("GD", f"gd_seed0/f{L}_brec0"),
                     ("Ours", f"ours_b{b}_seed0/f{L}_brec{b}_calval")]:
            todo.append((m, L, os.path.join(F, d, "finetuned.pt"), os.path.join(F, d, "posthoc_testcv.json")))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders = None
    results = []
    for name, L, ckpt, out in todo:
        npz = os.path.splitext(out)[0] + "_samples.npz"
        if os.path.exists(out) and os.path.exists(npz) and not args.force:
            results.append((name, L, json.load(open(out))))
            continue
        if not os.path.exists(ckpt):
            print(f"missing: {ckpt}")
            continue
        ck = torch.load(ckpt, map_location="cpu")
        if loaders is None:
            loaders = get_imagenet_loaders(args.data, ck.get("split_seed", 0), 0, args.batch_size, args.workers)
        model = build_r50(ck).to(device)
        lt, yt = collect_logits(model, loaders["test"], device)
        del model
        torch.cuda.empty_cache()
        res = crossfit(lt, yt, args.cv_seed)
        save_json(res, out)
        np.savez(npz, **crossfit.samples)
        results.append((name, L, res))
        print(f"{name:5s} {L:2d}%  ECE raw {res['raw']['ece']:.2f} | TS {res['ts']['ece']:.2f} | IR {res['ir']['ece']:.2f}", flush=True)

    print("\nResNet-50 / ImageNet, TS and IR fitted by 2-fold cross-fitting on the test set (single run)")
    print(f"{'lvl':>4} {'method':>6} | {'ECE':>6} {'TS-ECE':>7} {'TS-Ada':>7} {'IR-ECE':>7} {'IR-Ada':>7}")
    for name, L, r in results:
        print(f"{L:3d}% {name:>6} | {r['raw']['ece']:6.2f} {r['ts']['ece']:7.2f} {r['ts']['adaece']:7.2f} "
              f"{r['ir']['ece']:7.2f} {r['ir']['adaece']:7.2f}")


if __name__ == "__main__":
    main()
