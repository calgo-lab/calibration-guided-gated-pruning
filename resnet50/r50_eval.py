"""
Evaluation shared by r50_dense_eval.py and r50_finetune.py.

  * val split (held out of train): metrics + temperature fitted here
  * test (official ImageNet val, 50k): metrics before and after temperature scaling
  * MACs, parameters, latency (batch 1 and 64)
  * per-image confidence / correctness / NLL on test (raw and temperature-scaled) saved to
    test_samples.npz for the paired bootstrap (r50_bootstrap.py)
"""
import os

import numpy as np

from common import collect_logits, calibration_metrics, fit_temperature, save_json
from r50 import r50_macs, r50_latency, per_sample


def evaluate(model, loaders, device, out_dir, extra=None, latency=True):
    lv, yv = collect_logits(model, loaders["val"], device)
    lt, yt = collect_logits(model, loaders["test"], device)
    t = fit_temperature(lv, yv)
    ts = calibration_metrics(lt / t, yt)
    metrics = {
        "val": calibration_metrics(lv, yv),
        "test": calibration_metrics(lt, yt),
        "test_ts": {k: ts[k] for k in ("nll", "ece", "adaece", "brier")},
        "temperature": t,
        "val_nll_before_after_ts": [calibration_metrics(lv, yv)["nll"], calibration_metrics(lv / t, yv)["nll"]],
        "macs": r50_macs(model),
        "params": sum(p.numel() for p in model.parameters()),
        "n_val": len(yv), "n_test": len(yt),
    }
    if latency:
        metrics["latency"] = [r50_latency(model, device, 1), r50_latency(model, device, 64)]
    metrics.update(extra or {})
    os.makedirs(out_dir, exist_ok=True)
    raw, sc = per_sample(lt, yt), per_sample(lt, yt, t)
    tmp = os.path.join(out_dir, "test_samples.tmp.npz")
    np.savez_compressed(tmp, labels=yt.numpy().astype(np.int16),
                        conf=raw["conf"], correct=raw["correct"], nll=raw["nll"],
                        conf_ts=sc["conf"], correct_ts=sc["correct"], nll_ts=sc["nll"])
    os.replace(tmp, os.path.join(out_dir, "test_samples.npz"))
    save_json(metrics, os.path.join(out_dir, "metrics.json"))  # last: marks the run as finished
    return metrics
