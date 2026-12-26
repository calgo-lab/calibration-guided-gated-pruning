# Calibration-Aware Structured Pruning



Structured pruning usually decides which units to remove based on accuracy alone, which can leave the pruned network poorly calibrated. We add a differentiable calibration objective (soft-binned ECE, SB-ECE) to the loss from which unit importance is estimated, so that calibration influences both **which units are removed** and **how the pruned network is fine-tuned**. The method is built on the gated, gradient-based pruning framework of Gate Decorator.

<!-- optional: add the visual abstract here -->
<!-- ![Overview](figures/visual_abstract.png) -->

## Supported setups

| Architecture      | Datasets              | Pruned units                                                |
|-------------------|-----------------------|-------------------------------------------------------------|
| ResNet-56         | CIFAR-10, CIFAR-100   | internal channels of each basic block                       |
| WideResNet-28-10  | CIFAR-10, CIFAR-100   | internal + block-input channels, classifier inputs          |
| ResNet-50         | ImageNet              | internal channels of each bottleneck block                  |
| ViT-B/16, ViT-L/16 | CIFAR-10, CIFAR-100  | MLP neurons, attention/MLP branch inputs, classifier inputs |

Methods: **Ours** (calibration-aware selection and recovery), **Gate Decorator (GD)**, and **Network Slimming (NS)**, plus the ablation variants (GD / NS with calibration-aware recovery, ours without calibration-aware recovery).

## Repository structure

```
resnet56/    ResNet-56 on CIFAR-10/100
wrn/         WideResNet-28-10 on CIFAR-10/100
resnet50/    ResNet-50 on ImageNet
vit/         ViT-B/16 and ViT-L/16 on CIFAR-10/100
analysis/    significance tests and plots (model-independent)
configs/     hyperparameters of every setup
```

Each model folder is self-contained (its own `common.py`). Run its scripts from inside that folder; use `python <script>.py --help` to see all options.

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

All methods start from the same dense model. In each model folder, the stages are:

| Stage | ResNet-56 / WRN (`resnet56/`, `wrn/`) | ViT (`vit/`) |
|---|---|---|
| 1. Dense model | `train_dense.py` | `vit_train_dense.py` |
| 2. Pruning to all FLOP targets (GD and ours) | `gd_prune.py` | `vit_gd_prune.py` |
| 2. Pruning (Network Slimming baseline) | `ns_prune.py` | – |
| 3. Selection of the calibration weight β | `*_select_from_ckpts.py` | `vit_select_from_ckpts.py` |
| 4. Recovery fine-tuning | `finetune.py` | `vit_finetune.py` |
| 5. Post-hoc recalibration (TS, isotonic regression) | `posthoc_eval.py` | `posthoc_eval.py` |
| 6. Results tables | `*_compare.py` | `vit_compare.py` |
| 7. Stage-wise ablation | `*_ablation.py` | `vit_ablation.py` |
| 8. Overlap of retained units | `rq3_overlap.py` | `rq3_overlap.py` |

ResNet-50 on ImageNet uses the public torchvision weights as the dense model, so stage 1 is skipped (`resnet50/`).

### ViT-L/16

ViT-L/16 uses the same scripts as ViT-B/16. Only the dense model needs `--arch large`; the later stages read the architecture from the checkpoint. Keep the runs in `runs/vitl_*`, where `vit_compare.py --model large` expects them. Example for CIFAR-10, seed 0 (for CIFAR-100, replace `cifar10` with `cifar100` everywhere):

```bash
cd vit
# 1. dense model
python vit_train_dense.py --arch large --dataset cifar10 --seed 0 --out runs/vitl_dense

# 2. pruning: GD, and ours for every beta of the grid
D=runs/vitl_dense/cifar10_vit-large_seed0.pt
python vit_gd_prune.py --dense $D --out runs/vitl_prune/cifar10/gd_seed0
for b in 0.1 0.5 1.0; do
  python vit_gd_prune.py --dense $D --beta-sel $b --out runs/vitl_prune/cifar10/ours_b${b}_seed0
done

# 3. selection of beta per FLOP target (seed 0, validation split)
python vit_select_from_ckpts.py --prune-dir runs/vitl_prune/cifar10 --levels 10 30 50 70 80

# 4. recovery, e.g. 30% FLOP reduction with beta = 1.0
python vit_finetune.py --ckpt runs/vitl_prune/cifar10/gd_seed0/pruned_flops30.pt \
    --out runs/vitl_ft/cifar10/gd_seed0/f30_brec0
python vit_finetune.py --ckpt runs/vitl_prune/cifar10/ours_b1.0_seed0/pruned_flops30.pt \
    --beta-rec 1.0 --cal-from-val --cal-batch 32 \
    --out runs/vitl_ft/cifar10/ours_b1.0_seed0/f30_brec1.0_calval

# 5.-6. post-hoc recalibration and results table
python posthoc_eval.py --root runs/vitl_ft/cifar10 --fit-on testcv
python posthoc_eval.py --dense runs/vitl_dense/cifar10_vit-large_seed*.pt --fit-on testcv
python vit_compare.py --model large --dataset cifar10 --seeds 0
```

The ablation and overlap scripts take the ViT-L folders as arguments:

```bash
python vit_ablation.py --dataset cifar10 --level 30 --beta 1.0 \
    --ft-root runs/vitl_ft --ab-root runs/vitl_ablation --arch vitl
python rq3_overlap.py --dataset cifar10 --levels 30 --prune-root runs/vitl_prune --arch vitl
```

The operating point is 30% FLOP reduction on CIFAR-10 and 10% on CIFAR-100 (`--level` / `--levels`).

Activation checkpointing is switched on automatically for ViT-L/16, so that batch size 128 fits on a 32 GB GPU (`VIT_GRAD_CKPT=0` turns it off). If the fused attention kernel fails on an older GPU, set `VIT_SDPA=0` to use plain attention.

### Post-hoc recalibration and results

Example for one dataset

```bash
cd wrn
python posthoc_eval.py --root runs/ft/cifar100 --fit-on testcv
python posthoc_eval.py --dense runs/dense/cifar100_wrn28-10_seed*.pt --fit-on testcv
python wrn_compare.py --dataset cifar100 --seeds 0 1 2
```

CIFAR experiments use 3 seeds (0, 1, 2); ImageNet uses a single seed.

## Analysis

**Significance test between two methods.** Save the test-set logits of the runs, then compare two methods with a paired bootstrap over test images:

```bash
cd resnet56
python dump_logits.py --root runs/ft/cifar10 --level 50
python ../analysis/sig_test.py \
    --a runs/ft/cifar10/gd_seed{0,1,2}/f50_brec0/logits.npz \
    --b runs/ft/cifar10/ours_b0.5_seed{0,1,2}/f50_brec0.5_calval/logits.npz \
    --bootstrap 1000
```

The script reports, per seed and pooled over seeds, the difference in accuracy, ECE, AdaECE and NLL with a 95% confidence interval. Pass the files of both methods in the same seed order. Per-sample files (`test_samples.npz`, as saved for ImageNet) can be used instead of `logits.npz`.

**Accuracy and calibration over FLOP reduction.** Collect the metrics of all runs of a setup into a CSV, then plot all setups together:

```bash
cd resnet56
python ../analysis/collect_rq1.py --root runs/ft/cifar10 --setting "ResNet-56 / CIFAR-10" \
    --dense "runs/dense/cifar10_resnet56_seed*_posthoc_testcv.json" --out rq1_r56_c10.csv
# ... one CSV per setup ...
python ../analysis/plot_rq1.py --csv "rq1_*.csv" --out accuracy_calibration
```

## Metrics

Top-1 accuracy, ECE (15 equal-width bins), AdaECE (15 equal-mass bins), NLL, and ECE / AdaECE after temperature scaling and one-vs-rest isotonic regression. Efficiency is reported as FLOP reduction and the fraction of prunable units kept.

## Acknowledgements

The gated pruning framework follows [Gate Decorator](https://github.com/youzhonghui/gate-decorator-pruning) (You et al., NeurIPS 2019); SB-ECE follows Karandikar et al. (NeurIPS 2021).

## License

MIT
