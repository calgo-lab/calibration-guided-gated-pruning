"""
The shared dense model (0% row) for ImageNet: torchvision ResNet-50 (IMAGENET1K_V1).

  * evaluates it exactly like every pruned model (val split, test, temperature scaling,
    MACs, latency, per-image results for the bootstrap)
  * saves it as runs/dense/imagenet_r50.pt; GD, ours and NS all start from this file
  * doubles as the data check: test top-1 should be close to the published 76.13%

  python r50_dense_eval.py --data ./data/imagenet256
"""
import argparse
import os

import torch

from common import set_seed, save_json
from r50 import dense_r50, get_imagenet_loaders, save_model
from r50_eval import evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="./data/imagenet256")
    ap.add_argument("--out", default="runs/dense")
    ap.add_argument("--split-seed", type=int, default=0, help="fixes the val split held out of train")
    ap.add_argument("--val-per-class", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=8, help="0 if /dev/shm is too small")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    ckpt = os.path.join(args.out, "imagenet_r50.pt")
    res_dir = os.path.join(args.out, "imagenet_r50_eval")
    set_seed(args.split_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    L = get_imagenet_loaders(args.data, args.split_seed, 0, args.batch_size, args.workers,
                             args.val_per_class, 0.1, args.smoke)
    model = dense_r50().to(device)
    os.makedirs(args.out, exist_ok=True)
    if not os.path.exists(ckpt):
        save_model(model, ckpt, {"source": "torchvision IMAGENET1K_V1", "split_seed": args.split_seed,
                                 "val_per_class": args.val_per_class, "dataset": "imagenet"})
        print(f"saved {ckpt}", flush=True)
    m = evaluate(model, L, device, res_dir, extra={"method": "dense", "target": 0.0, "flops_reduction": 0.0})
    save_json(m, os.path.join(args.out, f"imagenet_r50_seed{args.split_seed}_metrics.json"))  # for collect_results.py
    print(f"test top-1 {m['test']['acc']:.2f}% (published 76.13%) | ECE {m['test']['ece']:.2f} | "
          f"AdaECE {m['test']['adaece']:.2f} | NLL {m['test']['nll']:.3f} | T = {m['temperature']:.3f} | "
          f"MACs {m['macs'] / 1e9:.3f}G", flush=True)


if __name__ == "__main__":
    main()
