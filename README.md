# Beyond Accuracy: Calibration-Aware Importance Estimation for Structured Pruning

Code for the paper

> **Beyond Accuracy: Calibration-Aware Importance Estimation for Structured Pruning**
> Pallavi Mitra, Felix Biessmann. *Under review at Neural Networks.*

Structured pruning usually decides which channels to remove based on accuracy alone, which can leave the pruned network poorly calibrated. We add a differentiable calibration objective (soft-binned ECE, SB-ECE) to the loss from which unit importance is estimated, so that calibration influences both **which units are removed** and **how the pruned network is fine-tuned**. The method is built on the gated, gradient-based pruning framework of Gate Decorator.

<!-- optional: add the visual abstract here -->
<!-- ![Overview](figures/visual_abstract.png) -->

## Supported setups

| Architecture      | Datasets              | Pruned units                                                |
|-------------------|-----------------------|-------------------------------------------------------------|
| ResNet-56         | CIFAR-10, CIFAR-100   | internal channels of each basic block                       |
| WideResNet-28-10  | CIFAR-10, CIFAR-100   | internal + block-input channels, classifier inputs          |
| ResNet-50         | ImageNet              | internal channels of each bottleneck block                  |
| ViT-B/16          | CIFAR-10, CIFAR-100   | MLP neurons, attention/MLP branch inputs, classifier inputs |

Methods: **Ours** (calibration-aware selection and recovery), **Gate Decorator (GD)**, and **Network Slimming (NS)**, plus the ablation variants (GD / NS with calibration-aware recovery, ours without calibration-aware recovery).

## Repository structure

```
src/          library code: models, gated normalization, SB-ECE, metrics, data
scripts/      entry points for each pipeline stage (see below)
configs/      one config per architecture–dataset
```

## Installation

```bash
git clone https://github.com/calgo-lab/calibration-guided-gated-pruning.git
cd calibration-guided-gated-pruning
pip install -r requirements.txt
```

Install PyTorch for your hardware separately, e.g. CUDA 12.4:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

## Data

- **CIFAR-10 / CIFAR-100** are downloaded automatically to `--data` (default `./data`).
- **ImageNet (ILSVRC-2012)** must be downloaded manually; set `--data` to the folder containing `train/` and `val/`. The official validation set is used as the test set.

A validation split is held out from the training data (5,000 images on CIFAR, drawn per seed; 10 images per class on ImageNet). It is used to select the calibration weight β and to compute the SB-ECE term during recovery.

## Pipeline

All methods start from the same dense model. The full pipeline for one setup is:

```bash
# 1. Dense model (CIFAR; ImageNet uses torchvision ResNet-50 weights)
python scripts/train_dense.py --arch wrn28-10 --dataset cifar100 --seed 0

# 2. Select the calibration weight β ∈ {0.1, 0.5, 1.0} (first seed only)
python scripts/select_beta.py --arch wrn28-10 --dataset cifar100

# 3. Prune to all FLOP targets (one trajectory, one checkpoint per target)
python scripts/prune.py --arch wrn28-10 --dataset cifar100 --method ours --seed 0
python scripts/prune.py --arch wrn28-10 --dataset cifar100 --method gd   --seed 0
python scripts/prune.py --arch wrn28-10 --dataset cifar100 --method ns   --seed 0

# 4. Recovery fine-tuning of every pruned checkpoint
python scripts/finetune.py --root runs/prune/cifar100

# 5. Post-hoc recalibration (TS + isotonic regression, 2-fold cross-fitting on test)
python scripts/posthoc_eval.py --root runs/ft/cifar100 --fit-on testcv
python scripts/posthoc_eval.py --dense runs/dense/cifar100_wrn28-10_seed*.pt --fit-on testcv

# 6. Bootstrap confidence intervals (ImageNet)
python scripts/bootstrap_posthoc.py --inputs Dense=dense.npz GD=gd_30.npz NS=ns_30.npz Ours=ours_30.npz \
    --ref GD NS --bootstrap 1000 --seed 0 --latex
```

Replace `--arch` / `--dataset` for the other setups (`resnet56`, `resnet50` + `imagenet`, `vit-b16`). All hyperparameters used in the paper are the defaults in `configs/`.

## Reproducing the paper

| Paper                                | Produced by                                |
|--------------------------------------|--------------------------------------------|
| RQ1: accuracy–calibration trade-off  | steps 1–4, `scripts/make_tables.py --rq1`  |
| RQ2: stage-wise ablation             | steps 1–4 with ablation variants, `--rq2`  |
| RQ3: overlap of retained units       | `scripts/overlap.py`                       |
| RQ4: post-hoc recalibration          | steps 5–6, `--rq4`                         |

CIFAR results use 3 seeds (`--seed 0 1 2`); ImageNet uses a single seed with bootstrap CIs.

## Metrics

Top-1 accuracy, ECE (15 equal-width bins), AdaECE (15 equal-mass bins), NLL, and ECE / AdaECE after temperature scaling and one-vs-rest isotonic regression. Efficiency is reported as FLOP reduction and the fraction of prunable units kept.



## Acknowledgements

The gated pruning framework follows [Gate Decorator](https://github.com/youzhonghui/gate-decorator-pruning) (You et al., NeurIPS 2019); SB-ECE follows Karandikar et al. (NeurIPS 2021).

## License

MIT
