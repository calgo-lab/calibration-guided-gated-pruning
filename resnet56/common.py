"""
Shared code for the faithful Gate Decorator (GD) + calibration pipeline
on pre-activation Wide-ResNets (CIFAR-10 / CIFAR-100).

Contents
  * seeding + CIFAR loaders with a fixed train/val split
  * WRN with per-block internal widths (`mids`) so pruned models are real,
    physically smaller networks
  * GatedBN (GD paper, App. A): z = phi * (x_hat + b), with phi := gamma,
    b := beta / gamma, gamma := 1 (frozen); merged back to plain BN after pruning
  * SB-ECE (Karandikar et al., 2021) as a differentiable loss
  * evaluation metrics: acc, NLL, ECE, AdaECE, Brier, temperature scaling
  * MAC (FLOP) counter on the actual module shapes
"""
import json
import math
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset

# ----------------------------------------------------------------------------
# Seeding / data
# ----------------------------------------------------------------------------
CIFAR_STATS = {
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    "cifar100": ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def _worker_init(worker_id):
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


HF_NAMES = {"cifar10": ("uoft-cs/cifar10", "label"),
            "cifar100": ("uoft-cs/cifar100", "fine_label")}


class HFImageDataset(torch.utils.data.Dataset):
    """Wraps a Hugging Face split (columns: 'img' + label column) as a torch Dataset."""

    def __init__(self, hf_split, transform, label_key):
        self.ds, self.transform, self.label_key = hf_split, transform, label_key

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        ex = self.ds[int(i)]
        return self.transform(ex["img"].convert("RGB")), int(ex[self.label_key])


def _load_splits(dataset, root, source, train_tf, test_tf, download):
    if source == "hf":
        from datasets import load_dataset  # pip install datasets
        name, label_key = HF_NAMES[dataset]
        ds = load_dataset(name, cache_dir=root)
        return (HFImageDataset(ds["train"], train_tf, label_key),
                HFImageDataset(ds["train"], test_tf, label_key),
                HFImageDataset(ds["test"], test_tf, label_key))
    DS = torchvision.datasets.CIFAR10 if dataset == "cifar10" else torchvision.datasets.CIFAR100
    return (DS(root, train=True, transform=train_tf, download=download),
            DS(root, train=True, transform=test_tf, download=download),
            DS(root, train=False, transform=test_tf, download=download))


def split_val(val_dataset, seed):
    """Fixed 50/50 split of the validation set (per dense seed): (cal_half, sel_half).
    cal_half feeds the SB-ECE term during recovery fine-tuning; sel_half is used for
    everything that must stay independent of it (val metrics, beta selection, TS, IR)."""
    n = len(val_dataset)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed + 3000)).tolist()
    return Subset(val_dataset, perm[:n // 2]), Subset(val_dataset, perm[n // 2:])


def get_loaders(dataset, root, seed, batch_size=128, val_size=5000,
                num_workers=4, subset=None, download=False, source="hf", cal_size=0, cal_batch=128):
    """Train (augmented), val (no aug, held out of the training set) and test.

    The validation split is 5,000 images held out of the 50k TRAINING set; the
    official test set is never used for training or selection. The split depends
    only on `seed` (the dense-model seed), so for a given seed every method,
    every pruning run and every beta value sees exactly the same split.
    source: 'hf' (Hugging Face uoft-cs/cifar10 / uoft-cs/cifar100) or 'torchvision'.
    cal_size > 0: the last cal_size training images (fixed per seed) are removed from the
    training loader and served by train_loader.cal_loader (no augmentation, shuffled) --
    a held-out calibration split for the SB-ECE term."""
    mean, std = CIFAR_STATS[dataset]
    train_tf = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(),
                          T.ToTensor(), T.Normalize(mean, std)])
    test_tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
    train_aug, train_plain, test = _load_splits(dataset, root, source, train_tf, test_tf, download)

    perm = torch.randperm(len(train_aug), generator=torch.Generator().manual_seed(seed)).tolist()
    val_idx, tr_idx = perm[:val_size], perm[val_size:]
    if subset:  # smoke tests only
        tr_idx, val_idx = tr_idx[:subset], val_idx[:max(subset // 5, 64)]
        test = Subset(test, list(range(max(subset // 5, 64))))

    cal_idx = []
    if cal_size:
        cal_idx, tr_idx = tr_idx[-cal_size:], tr_idx[:-cal_size]
    g = torch.Generator().manual_seed(seed)
    kw = dict(num_workers=num_workers, pin_memory=torch.cuda.is_available(),
              worker_init_fn=_worker_init)
    train_loader = DataLoader(Subset(train_aug, tr_idx), batch_size=batch_size,
                              shuffle=True, drop_last=True, generator=g, **kw)
    val_loader = DataLoader(Subset(train_plain, val_idx), batch_size=500, shuffle=False, **kw)
    test_loader = DataLoader(test, batch_size=500, shuffle=False, **kw)
    train_loader.cal_loader = None
    if cal_idx:
        gc = torch.Generator().manual_seed(seed + 1000)
        train_loader.cal_loader = DataLoader(Subset(train_plain, cal_idx), batch_size=cal_batch,
                                             shuffle=True, drop_last=True, generator=gc, **kw)
    return train_loader, val_loader, test_loader


# ----------------------------------------------------------------------------
# Pre-activation Wide-ResNet with prunable widths
#   * internal width of every block (conv1 output -> bn2 -> conv2 input)
#   * input selection of every block (which residual-stream channels feed
#     bn1 -> conv1 / 1x1 shortcut), like Network Slimming's `select` layer
#   * input selection of the final bn1 -> fc
# The residual stream itself keeps its width (pre-activation network).
# ----------------------------------------------------------------------------
class WideBasic(nn.Module):
    """[select] -> bn1 -> relu -> conv1 (n_in -> mid) -> bn2 -> relu -> conv2 (mid -> out)
    (+ shortcut: identity on x, or 1x1 conv on the activated selected input)."""

    def __init__(self, in_planes, mid, out_planes, stride, n_in=None):
        super().__init__()
        n_in = in_planes if n_in is None else n_in
        self.in_planes = in_planes
        self.register_buffer("in_idx", torch.arange(n_in) if n_in == in_planes
                             else torch.zeros(n_in, dtype=torch.long))
        self.bn1 = nn.BatchNorm2d(n_in)
        self.conv1 = nn.Conv2d(n_in, mid, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(mid)
        self.conv2 = nn.Conv2d(mid, out_planes, 3, 1, 1, bias=False)
        self.shortcut = None
        if stride != 1 or in_planes != out_planes:
            self.shortcut = nn.Conv2d(n_in, out_planes, 1, stride, 0, bias=False)

    def forward(self, x):
        xs = x if self.in_idx.numel() == self.in_planes else x.index_select(1, self.in_idx)
        a = F.relu(self.bn1(xs))
        out = self.conv1(a)
        out = self.conv2(F.relu(self.bn2(out)))
        return out + (self.shortcut(a) if self.shortcut is not None else x)


class WideResNet(nn.Module):
    def __init__(self, depth=28, widen=10, num_classes=10, mids=None, ins=None, n_fin=None):
        super().__init__()
        assert (depth - 4) % 6 == 0
        n = (depth - 4) // 6
        widths = [16, 16 * widen, 32 * widen, 64 * widen]
        if mids is None:
            mids = [widths[1]] * n + [widths[2]] * n + [widths[3]] * n
        assert len(mids) == 3 * n
        self.depth, self.widen, self.num_classes = depth, widen, num_classes

        self.conv1 = nn.Conv2d(3, widths[0], 3, 1, 1, bias=False)
        blocks, in_planes, k = [], widths[0], 0
        for stage, stride in zip(range(3), (1, 2, 2)):
            layer = []
            for i in range(n):
                layer.append(WideBasic(in_planes, mids[k], widths[stage + 1],
                                       stride if i == 0 else 1,
                                       None if ins is None else ins[k]))
                in_planes = widths[stage + 1]
                k += 1
            blocks.append(nn.Sequential(*layer))
        self.layer1, self.layer2, self.layer3 = blocks
        self.final_planes = widths[3]
        n_fin = widths[3] if n_fin is None else n_fin
        self.register_buffer("out_idx", torch.arange(n_fin) if n_fin == widths[3]
                             else torch.zeros(n_fin, dtype=torch.long))
        self.bn1 = nn.BatchNorm2d(n_fin)
        self.fc = nn.Linear(n_fin, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.zeros_(m.bias)

    def blocks(self):
        return list(self.layer1) + list(self.layer2) + list(self.layer3)

    def mids(self):
        return [b.conv1.out_channels for b in self.blocks()]

    def arch(self):
        """Everything needed to rebuild a (pruned) model of the same shape."""
        return {"depth": self.depth, "widen": self.widen, "num_classes": self.num_classes,
                "mids": self.mids(), "ins": [b.conv1.in_channels for b in self.blocks()],
                "n_fin": self.fc.in_features}

    def forward(self, x):
        out = self.conv1(x)
        out = self.layer3(self.layer2(self.layer1(out)))
        if self.out_idx.numel() != self.final_planes:
            out = out.index_select(1, self.out_idx)
        out = F.relu(self.bn1(out))
        out = F.adaptive_avg_pool2d(out, 1).flatten(1)
        return self.fc(out)


def build_wrn(ck):
    """Rebuild a WRN (or a ResNet-56, if ck["model"] == "resnet") from a checkpoint dict
    and load its weights. Older dense WRN checkpoints without index buffers load fine."""
    if ck.get("model") == "resnet":
        return build_resnet(ck)
    model = WideResNet(ck["depth"], ck["widen"], ck["num_classes"], mids=ck.get("mids"),
                       ins=ck.get("ins"), n_fin=ck.get("n_fin"))
    missing, unexpected = model.load_state_dict(ck["state_dict"], strict=False)
    bad = [k for k in missing if not (k.endswith("in_idx") or k.endswith("out_idx"))]
    if bad or unexpected:
        raise RuntimeError(f"state_dict mismatch: missing {bad}, unexpected {unexpected}")
    if missing and (ck.get("ins") is not None or ck.get("n_fin") is not None):
        raise RuntimeError("pruned checkpoint without index buffers")
    return model


# ----------------------------------------------------------------------------
# ResNet-56 for CIFAR (He et al. 2016; the Gate Decorator paper's CIFAR benchmark)
#   post-activation basic blocks: conv1 -> bn1 -> relu -> conv2 -> bn2 (+ shortcut) -> relu
#   shortcut "option A": parameter-free (stride-2 subsampling + zero-padded channels)
#   3 stages x 9 blocks, widths 16 / 32 / 64, ~0.85M parameters, ~125M MACs
# Prunable unit per block: ('mid', i) = the block's inner channels
#   (conv1 outputs, bn1, conv2 inputs); residual widths, stem and fc are kept.
# ----------------------------------------------------------------------------
class ResBasic(nn.Module):
    def __init__(self, in_planes, mid, out_planes, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, mid, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid)
        self.conv2 = nn.Conv2d(mid, out_planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_planes)
        self.stride, self.pad = stride, out_planes - in_planes

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        sc = x
        if self.stride != 1 or self.pad:
            sc = x[:, :, ::self.stride, ::self.stride]
            if self.pad:
                sc = F.pad(sc, (0, 0, 0, 0, self.pad // 2, self.pad - self.pad // 2))
        return F.relu(out + sc)


class ResNetCifar(nn.Module):
    is_resnet = True

    def __init__(self, depth=56, num_classes=10, mids=None):
        super().__init__()
        assert (depth - 2) % 6 == 0
        n = (depth - 2) // 6
        widths = [16, 32, 64]
        if mids is None:
            mids = [16] * n + [32] * n + [64] * n
        assert len(mids) == 3 * n
        self.depth, self.num_classes = depth, num_classes
        self.conv1 = nn.Conv2d(3, 16, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        blocks, in_planes, k = [], 16, 0
        for stage, stride in zip(range(3), (1, 2, 2)):
            layer = []
            for i in range(n):
                layer.append(ResBasic(in_planes, mids[k], widths[stage], stride if i == 0 else 1))
                in_planes = widths[stage]
                k += 1
            blocks.append(nn.Sequential(*layer))
        self.layer1, self.layer2, self.layer3 = blocks
        self.fc = nn.Linear(64, num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def blocks(self):
        return list(self.layer1) + list(self.layer2) + list(self.layer3)

    def mids(self):
        return [b.conv1.out_channels for b in self.blocks()]

    def arch(self):
        return {"model": "resnet", "depth": self.depth, "num_classes": self.num_classes, "mids": self.mids()}

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer3(self.layer2(self.layer1(out)))
        return self.fc(F.adaptive_avg_pool2d(out, 1).flatten(1))


def is_resnet(model):
    return getattr(model, "is_resnet", False)


def build_resnet(ck):
    model = ResNetCifar(ck["depth"], ck["num_classes"], mids=ck.get("mids"))
    model.load_state_dict(ck["state_dict"], strict=True)
    return model


# ----------------------------------------------------------------------------
# Gated BatchNorm (Gate Decorator, App. A)
# ----------------------------------------------------------------------------
class GatedBN(nn.Module):
    """z = phi * (x_hat + b). Built from a trained BN with phi := gamma,
    b := beta / gamma, gamma := 1 (not a parameter any more, i.e. frozen)."""

    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        super().__init__()
        self.norm = nn.BatchNorm2d(num_features, eps=eps, momentum=momentum, affine=False)
        self.gate = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    @classmethod
    def from_bn(cls, bn: nn.BatchNorm2d):
        """As in the official code (prune/universal.py, extract_from_bn):
        b := clamp(beta / gamma, -10, 10), phi := gamma, gamma := 1 (frozen)."""
        g = cls(bn.num_features, bn.eps, bn.momentum).to(bn.weight.device)
        gamma = bn.weight.data.clone()
        g.gate.data.copy_(gamma)
        g.bias.data.copy_(torch.clamp(bn.bias.data / gamma, -10, 10))
        g.norm.running_mean.copy_(bn.running_mean)
        g.norm.running_var.copy_(bn.running_var)
        g.norm.num_batches_tracked.copy_(bn.num_batches_tracked)
        return g

    def forward(self, x):
        x = self.norm(x)
        return self.gate.view(1, -1, 1, 1) * (x + self.bias.view(1, -1, 1, 1))

    def to_bn(self):
        """Merge back: gamma := phi, beta := b * phi."""
        bn = nn.BatchNorm2d(self.gate.numel(), eps=self.norm.eps,
                            momentum=self.norm.momentum).to(self.gate.device)
        bn.weight.data.copy_(self.gate.data)
        bn.bias.data.copy_(self.bias.data * self.gate.data)
        bn.running_mean.copy_(self.norm.running_mean)
        bn.running_var.copy_(self.norm.running_var)
        bn.num_batches_tracked.copy_(self.norm.num_batches_tracked)
        return bn

    def subset(self, keep):
        g = GatedBN(len(keep), self.norm.eps, self.norm.momentum).to(self.gate.device)
        g.gate.data.copy_(self.gate.data[keep])
        g.bias.data.copy_(self.bias.data[keep])
        g.norm.running_mean.copy_(self.norm.running_mean[keep])
        g.norm.running_var.copy_(self.norm.running_var[keep])
        g.norm.num_batches_tracked.copy_(self.norm.num_batches_tracked)
        return g


def _bn_subset(bn, keep):
    if isinstance(bn, GatedBN):
        return bn.subset(keep)
    new = nn.BatchNorm2d(len(keep), eps=bn.eps, momentum=bn.momentum).to(bn.weight.device)
    new.weight.data.copy_(bn.weight.data[keep])
    new.bias.data.copy_(bn.bias.data[keep])
    new.running_mean.copy_(bn.running_mean[keep])
    new.running_var.copy_(bn.running_var[keep])
    new.num_batches_tracked.copy_(bn.num_batches_tracked)
    return new


def decorate(model, gate_inputs=True):
    """Gate Decorator gates every BN (official code: GatedBatchNorm2d.transform).
    ResNet-56: only bn1 of each block (inner channels; residual widths are kept).
    bn2 of each block   -> internal channels  (unit 'mid')
    bn1 of each block   -> input selection    (unit 'in')   [if gate_inputs]
    final bn1           -> classifier inputs  (unit 'fin')  [if gate_inputs]"""
    if is_resnet(model):
        for b in model.blocks():
            b.bn1 = GatedBN.from_bn(b.bn1)
        return model
    for b in model.blocks():
        b.bn2 = GatedBN.from_bn(b.bn2)
        if gate_inputs:
            b.bn1 = GatedBN.from_bn(b.bn1)
    if gate_inputs:
        model.bn1 = GatedBN.from_bn(model.bn1)
    return model


def undecorate(model):
    """Merge every GatedBN back into a plain BN. Modifies in place."""
    for b in model.blocks():
        for name in ("bn1", "bn2"):
            if isinstance(getattr(b, name), GatedBN):
                setattr(b, name, getattr(b, name).to_bn())
    if isinstance(model.bn1, GatedBN):
        model.bn1 = model.bn1.to_bn()
    return model


def prune_units(model):
    """List of prunable units: ('in', i), ('mid', i), ('fin', None). ResNet-56: ('mid', i)."""
    if is_resnet(model):
        return [("mid", i) for i, b in enumerate(model.blocks()) if isinstance(b.bn1, GatedBN)]
    units = []
    for i, b in enumerate(model.blocks()):
        if isinstance(b.bn1, GatedBN):
            units.append(("in", i))
        if isinstance(b.bn2, GatedBN):
            units.append(("mid", i))
    if isinstance(model.bn1, GatedBN):
        units.append(("fin", None))
    return units


def unit_bn(model, unit):
    kind, i = unit
    if is_resnet(model):
        return model.blocks()[i].bn1
    if kind == "fin":
        return model.bn1
    b = model.blocks()[i]
    return b.bn1 if kind == "in" else b.bn2


def unit_size(model, unit):
    bn = unit_bn(model, unit)
    return bn.gate.numel() if isinstance(bn, GatedBN) else bn.num_features


def gates(model):
    return [unit_bn(model, u).gate for u in prune_units(model)]


# ----------------------------------------------------------------------------
# Physical pruning
# ----------------------------------------------------------------------------
@torch.no_grad()
def prune_block(block: WideBasic, keep):
    """Remove internal channels: conv1 outputs, bn2, conv2 inputs."""
    keep_t = torch.as_tensor(keep, device=block.conv1.weight.device, dtype=torch.long)
    old1, old2 = block.conv1, block.conv2
    new1 = nn.Conv2d(old1.in_channels, len(keep), 3, old1.stride, 1, bias=False).to(old1.weight.device)
    new1.weight.copy_(old1.weight[keep_t])
    new2 = nn.Conv2d(len(keep), old2.out_channels, 3, 1, 1, bias=False).to(old2.weight.device)
    new2.weight.copy_(old2.weight[:, keep_t])
    block.conv1, block.conv2 = new1, new2
    block.bn2 = _bn_subset(block.bn2, keep_t)


@torch.no_grad()
def prune_block_inputs(block: WideBasic, keep):
    """Remove input channels: select index, bn1, conv1 inputs, 1x1 shortcut inputs."""
    dev = block.conv1.weight.device
    keep_t = torch.as_tensor(keep, device=dev, dtype=torch.long)
    block.in_idx = block.in_idx[keep_t]
    block.bn1 = _bn_subset(block.bn1, keep_t)
    old = block.conv1
    new = nn.Conv2d(len(keep), old.out_channels, 3, old.stride, 1, bias=False).to(dev)
    new.weight.copy_(old.weight[:, keep_t])
    block.conv1 = new
    if block.shortcut is not None:
        old = block.shortcut
        new = nn.Conv2d(len(keep), old.out_channels, 1, old.stride, 0, bias=False).to(dev)
        new.weight.copy_(old.weight[:, keep_t])
        block.shortcut = new


@torch.no_grad()
def prune_final_inputs(model: WideResNet, keep):
    """Remove classifier input channels: final select index, final bn1, fc inputs."""
    dev = model.fc.weight.device
    keep_t = torch.as_tensor(keep, device=dev, dtype=torch.long)
    model.out_idx = model.out_idx[keep_t]
    model.bn1 = _bn_subset(model.bn1, keep_t)
    old = model.fc
    new = nn.Linear(len(keep), old.out_features).to(dev)
    new.weight.copy_(old.weight[:, keep_t])
    new.bias.copy_(old.bias)
    model.fc = new


@torch.no_grad()
def prune_resblock(block, keep):
    """ResNet-56: remove inner channels -- conv1 outputs, bn1, conv2 inputs."""
    dev = block.conv1.weight.device
    keep_t = torch.as_tensor(keep, device=dev, dtype=torch.long)
    old1, old2 = block.conv1, block.conv2
    new1 = nn.Conv2d(old1.in_channels, len(keep), 3, old1.stride, 1, bias=False).to(dev)
    new1.weight.copy_(old1.weight[keep_t])
    new2 = nn.Conv2d(len(keep), old2.out_channels, 3, 1, 1, bias=False).to(dev)
    new2.weight.copy_(old2.weight[:, keep_t])
    block.conv1, block.conv2 = new1, new2
    block.bn1 = _bn_subset(block.bn1, keep_t)


def prune_unit(model, unit, keep):
    kind, i = unit
    if is_resnet(model):
        prune_resblock(model.blocks()[i], keep)
    elif kind == "mid":
        prune_block(model.blocks()[i], keep)
    elif kind == "in":
        prune_block_inputs(model.blocks()[i], keep)
    else:
        prune_final_inputs(model, keep)


# ----------------------------------------------------------------------------
# MACs (= "FLOPs" in most pruning papers): Conv2d + Linear, on real shapes
# ----------------------------------------------------------------------------
@torch.no_grad()
def count_macs(model, input_size=(1, 3, 32, 32), per_module=False):
    macs, hooks = {}, []

    def conv_hook(name):
        def h(m, inp, out):
            k = m.kernel_size[0] * m.kernel_size[1]
            macs[name] = out.numel() // out.shape[0] * (m.in_channels // m.groups) * k
        return h

    def lin_hook(name):
        def h(m, inp, out):
            macs[name] = m.in_features * m.out_features
        return h

    for name, m in model.named_modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook(name)))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(lin_hook(name)))
    was = model.training
    model.eval()
    dev = next(model.parameters()).device
    model(torch.zeros(input_size, device=dev))
    model.train(was)
    for h in hooks:
        h.remove()
    return macs if per_module else sum(macs.values())


def unit_channel_costs(model, units):
    """MACs saved by removing ONE channel from each unit (exact: the affected
    conv / linear MACs are linear in that channel count)."""
    per = count_macs(model, per_module=True)
    n = len(model.layer1)
    costs = []
    for kind, i in units:
        if kind == "fin":
            costs.append(per["fc"] / model.fc.in_features)
            continue
        name = f"layer{i // n + 1}.{i % n}"
        b = model.blocks()[i]
        if kind == "mid":
            costs.append((per[f"{name}.conv1"] + per[f"{name}.conv2"]) / b.conv1.out_channels)
        else:
            c = per[f"{name}.conv1"] + per.get(f"{name}.shortcut", 0)
            costs.append(c / b.conv1.in_channels)
    return costs


# ----------------------------------------------------------------------------
# SB-ECE loss (Karandikar et al., NeurIPS 2021) -- soft binning of confidences
# ----------------------------------------------------------------------------
def sb_ece(logits, targets, n_bins=15, temperature=0.01, p=2):
    probs = F.softmax(logits.float(), dim=1)
    conf, pred = probs.max(1)
    correct = (pred == targets).float()  # not differentiable (as in the paper)
    centers = (torch.arange(n_bins, device=logits.device, dtype=torch.float32) + 0.5) / n_bins
    u = F.softmax(-(conf[:, None] - centers[None, :]) ** 2 / temperature, dim=1)  # N x M
    mass = u.sum(0) + 1e-12
    avg_conf = (u * conf[:, None]).sum(0) / mass
    avg_acc = (u * correct[:, None]).sum(0) / mass
    val = ((mass / conf.numel()) * (avg_acc - avg_conf).abs() ** p).sum()
    return (val + 1e-12) ** (1.0 / p)


# ----------------------------------------------------------------------------
# Training helpers
# ----------------------------------------------------------------------------
def triangle_lr(step, total, lo=1e-3, hi=1e-2):
    """GD paper's 1-cycle: lo -> hi over the first half, back to lo over the second."""
    half = max(total / 2, 1)
    frac = step / half if step < half else 2 - step / half
    return lo + (hi - lo) * max(0.0, min(1.0, frac))


def param_groups(model, weight_decay):
    """Weight decay on conv / linear weights only (not on gates, biases, BN)."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (decay if p.ndim > 1 else no_decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0}]


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------
@torch.no_grad()
def collect_logits(model, loader, device):
    model.eval()
    L, Y = [], []
    for x, y in loader:
        L.append(model(x.to(device, non_blocking=True)).float().cpu())
        Y.append(y)
    return torch.cat(L), torch.cat(Y)


def _ece_from_bins(conf, correct, edges_idx):
    n, err = len(conf), 0.0
    for idx in edges_idx:
        if len(idx) == 0:
            continue
        err += len(idx) / n * abs(correct[idx].mean() - conf[idx].mean())
    return float(err)


def calibration_metrics(logits, y, n_bins=15):
    probs = F.softmax(logits, 1)
    conf, pred = probs.max(1)
    correct = (pred == y).float()
    conf_np, corr_np = conf.numpy(), correct.numpy()

    # equal-width ECE
    edges = np.linspace(0, 1, n_bins + 1)
    bins = [np.where((conf_np > lo) & (conf_np <= hi))[0] for lo, hi in zip(edges[:-1], edges[1:])]
    ece = _ece_from_bins(conf_np, corr_np, bins)
    # equal-mass (adaptive) ECE
    order = np.argsort(conf_np)
    ada = _ece_from_bins(conf_np, corr_np, np.array_split(order, n_bins))

    onehot = F.one_hot(y, logits.shape[1]).float()
    return {
        "acc": 100.0 * correct.mean().item(),
        "nll": F.cross_entropy(logits, y).item(),
        "ece": 100.0 * ece,
        "adaece": 100.0 * ada,
        "brier": ((probs - onehot) ** 2).sum(1).mean().item(),
    }


def fit_temperature(logits, y):
    """Temperature scaling: minimise NLL on the given (validation) logits."""
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp())


def full_evaluation(model, val_loader, test_loader, device, samples_dir=None):
    """Metrics on val and test (+ temperature scaling fitted on val). With samples_dir, also
    writes <samples_dir>/test_samples.npz: per-image confidence, correctness and NLL on test,
    raw and temperature-scaled (input of the paired bootstrap, bootstrap.py)."""
    lv, yv = collect_logits(model, val_loader, device)
    lt, yt = collect_logits(model, test_loader, device)
    t = fit_temperature(lv, yv)
    out = {"val": calibration_metrics(lv, yv), "test": calibration_metrics(lt, yt),
           "temperature": t}
    ts = calibration_metrics(lt / t, yt)
    out["test_ts"] = {"nll": ts["nll"], "ece": ts["ece"], "adaece": ts["adaece"], "brier": ts["brier"]}
    out["val_nll_before_after_ts"] = [calibration_metrics(lv, yv)["nll"],
                                      calibration_metrics(lv / t, yv)["nll"]]
    if samples_dir is not None:
        save_test_samples(lt, yt, t, samples_dir)
    return out


@torch.no_grad()
def save_test_samples(logits, y, t, out_dir):
    def per(temp):
        lp = torch.log_softmax(logits.float() / temp, 1)
        conf, pred = lp.exp().max(1)
        return (conf.numpy().astype(np.float32), (pred == y).numpy().astype(np.uint8),
                (-lp.gather(1, y[:, None])[:, 0]).numpy().astype(np.float32))
    c, k, n = per(1.0)
    ct, kt, nt = per(t)
    os.makedirs(out_dir, exist_ok=True)
    tmp = os.path.join(out_dir, "test_samples.tmp.npz")
    np.savez_compressed(tmp, labels=y.numpy().astype(np.int16), conf=c, correct=k, nll=n,
                        conf_ts=ct, correct_ts=kt, nll_ts=nt, temperature=np.float32(t))
    os.replace(tmp, os.path.join(out_dir, "test_samples.npz"))


@torch.no_grad()
def measure_latency(model, device, batch_size=1, iters=100, warmup=20):
    model.eval()
    x = torch.randn(batch_size, 3, 32, 32, device=device)
    for _ in range(warmup):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            model(x)
        end.record()
        torch.cuda.synchronize()
        ms = start.elapsed_time(end) / iters
    else:
        import time
        t0 = time.perf_counter()
        for _ in range(iters):
            model(x)
        ms = (time.perf_counter() - t0) * 1000 / iters
    return {"batch_size": batch_size, "ms_per_batch": ms, "ms_per_image": ms / batch_size}


def save_json(obj, path):
    """Atomic: write to a temporary file, then rename. If the disk is full, the
    previous version of the file stays intact."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def atomic_torch_save(obj, path):
    """torch.save to a temporary file, then rename (no half-written checkpoints)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):  # do not leave a half-written file eating the quota
            os.remove(tmp)
        raise


def load_json_or_empty(path):
    """Read a JSON list; return [] if the file is missing, empty or damaged."""
    if not os.path.exists(path):
        return []
    try:
        with open(path) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        print(f"{path} is empty or damaged -> starting a new log", flush=True)
        return []
