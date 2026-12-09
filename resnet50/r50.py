"""
ResNet-50 / ImageNet parts of the pipeline (everything else is shared in common.py).

Data
  * reads the resized ImageNet folders written by prepare_imagenet_hf.py:
      <data>/train/<wnid>/*.JPEG   (1,281,167 images)
      <data>/val/<wnid>/*.JPEG     (50,000 images = our TEST set)
  * the file list is scanned once and cached in <data>/_index_<split>.json
  * validation split: --val-per-class images per class held out of train (fixed by --split-seed)
  * tick/tock subset: a fixed random fraction of the remaining train images
  * loaders return uint8 images as NumPy arrays: worker processes pass them through a
    normal pipe, so the small /dev/shm of our pods is not used; the model converts and
    normalises on the GPU

Model
  * torchvision ResNet-50 (v1.5 bottlenecks) wrapped in R50, which normalises the input
  * prunable units = the two inner channel groups of every bottleneck:
      ('c1', i): output channels of conv1 / bn1 of block i  (also conv2's inputs)
      ('c2', i): output channels of conv2 / bn2 of block i  (also conv3's inputs)
    16 blocks -> 32 units, 7,552 channels. Residual widths, the stem and the
    classifier are not pruned.
  * pruning is physical: convs and BNs are rebuilt with fewer channels
"""
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from common import GatedBN, _bn_subset, atomic_torch_save, _worker_init

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def file_index(root, split):
    """[(relative path, label)], labels = position of the wnid folder in sorted order
    (= the standard torchvision class order). Cached after the first scan."""
    cache = os.path.join(root, f"_index_{split}.json")
    if os.path.exists(cache):
        try:
            with open(cache) as f:
                return [tuple(x) for x in json.load(f)]
        except Exception:
            pass
    base = os.path.join(root, split)
    classes = sorted(d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d)))
    assert len(classes) == 1000, f"{base}: expected 1000 class folders, found {len(classes)}"
    items = []
    for label, c in enumerate(classes):
        for f in sorted(os.listdir(os.path.join(base, c))):
            if f.endswith(".JPEG"):
                items.append((f"{split}/{c}/{f}", label))
    tmp = cache + ".tmp"
    with open(tmp, "w") as f:
        json.dump(items, f)
    os.replace(tmp, cache)
    return items


class ImageList(Dataset):
    def __init__(self, root, items, transform):
        self.root, self.items, self.transform = root, items, transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        with open(os.path.join(self.root, path), "rb") as f:
            img = Image.open(f).convert("RGB")
        return self.transform(img), label


def to_chw_uint8(img):
    """PIL image -> uint8 numpy array (3, H, W). NumPy, not a tensor: worker processes then
    send batches through a normal pipe instead of /dev/shm (which is tiny in our pods)."""
    return np.asarray(img, dtype=np.uint8).transpose(2, 0, 1).copy()


TRAIN_TF = T.Compose([T.RandomResizedCrop(224), T.RandomHorizontalFlip(), to_chw_uint8])
EVAL_TF = T.Compose([T.Resize(256), T.CenterCrop(224), to_chw_uint8])


def collate_np(batch):
    return (np.stack([b[0] for b in batch]), np.asarray([b[1] for b in batch], dtype=np.int64))


class NumpyLoader:
    """DataLoader whose workers return NumPy batches (no shared memory); yields torch tensors."""

    def __init__(self, dataset, **kw):
        self.loader = DataLoader(dataset, collate_fn=collate_np, **kw)
        self.dataset = dataset

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        for x, y in self.loader:
            yield torch.from_numpy(x), torch.from_numpy(y)


def split_indices(train_items, split_seed, val_per_class, tick_frac):
    """Fixed split of the train folder: val (per class), train (rest), tick subset of train."""
    labels = np.array([l for _, l in train_items])
    rng = np.random.RandomState(split_seed)
    val = []
    for c in range(1000):
        idx = np.where(labels == c)[0]
        val.extend(rng.choice(idx, val_per_class, replace=False).tolist())
    val = sorted(val)
    vs = set(val)
    train = [i for i in range(len(train_items)) if i not in vs]
    n_tick = max(1, int(round(len(train) * tick_frac)))
    tick = sorted(rng.choice(train, n_tick, replace=False).tolist())
    return train, val, tick


def get_imagenet_loaders(root, split_seed=0, data_seed=0, batch_size=128, workers=8,
                         val_per_class=10, tick_frac=0.1, smoke=False):
    """Returns dict of loaders: train (full train minus val), tick (subset), val (held out
    of train), test (official val folder). smoke=True: tiny subsets for a quick test."""
    train_items = file_index(root, "train")
    test_items = file_index(root, "val")
    tr, va, ti = split_indices(train_items, split_seed, val_per_class, tick_frac)
    if smoke:
        rng = np.random.RandomState(0)
        tr = sorted(rng.choice(tr, 2048, replace=False).tolist())
        ti = tr[:1024]
        va = va[:1000]
        test_items = [test_items[i] for i in rng.choice(len(test_items), 1000, replace=False)]
    g = torch.Generator().manual_seed(data_seed)
    kw = dict(num_workers=workers, worker_init_fn=_worker_init)

    def mk(items, tf, shuffle):
        ds = ImageList(root, items, tf)
        return NumpyLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=shuffle,
                           generator=g if shuffle else None, **kw)

    return {
        "train": mk([train_items[i] for i in tr], TRAIN_TF, True),
        "tick": mk([train_items[i] for i in ti], TRAIN_TF, True),
        "val": mk([train_items[i] for i in va], EVAL_TF, False),
        "test": mk(test_items, EVAL_TF, False),
    }


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
class R50(nn.Module):
    """torchvision ResNet-50 + input normalisation on the GPU (input: uint8 or float in [0, 1]).
    With amp=True the forward pass runs in fp16 autocast; logits are returned in fp32."""

    def __init__(self, net, amp=True):
        super().__init__()
        self.net = net
        self.amp = amp
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, x):
        if x.dtype == torch.uint8:
            x = x.float().div_(255)
        x = (x - self.mean) / self.std
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp and x.is_cuda):
            out = self.net(x)
        return out.float()

    def blocks(self):
        return [b for layer in (self.net.layer1, self.net.layer2, self.net.layer3, self.net.layer4)
                for b in layer]

    def block_names(self):
        return [f"net.layer{li}.{bi}" for li, layer in
                enumerate((self.net.layer1, self.net.layer2, self.net.layer3, self.net.layer4), 1)
                for bi in range(len(layer))]

    def arch(self):
        return {"widths": [[b.conv1.out_channels, b.conv2.out_channels] for b in self.blocks()]}


def _conv_subset(conv, out_keep=None, in_keep=None):
    w = conv.weight.data
    if out_keep is not None:
        w = w[torch.as_tensor(out_keep, device=w.device)]
    if in_keep is not None:
        w = w[:, torch.as_tensor(in_keep, device=w.device)]
    new = nn.Conv2d(w.shape[1], w.shape[0], conv.kernel_size, conv.stride, conv.padding,
                    conv.dilation, groups=1, bias=conv.bias is not None).to(w.device)
    new.weight.data.copy_(w)
    if conv.bias is not None:
        b = conv.bias.data
        new.bias.data.copy_(b[torch.as_tensor(out_keep, device=b.device)] if out_keep is not None else b)
    return new


def _shrink_block(b, c1, c2):
    """Give block b inner widths c1, c2 (first channels; used to rebuild shapes before loading)."""
    b.conv1 = _conv_subset(b.conv1, out_keep=list(range(c1)))
    b.bn1 = _bn_subset(b.bn1, list(range(c1)))
    b.conv2 = _conv_subset(b.conv2, out_keep=list(range(c2)), in_keep=list(range(c1)))
    b.bn2 = _bn_subset(b.bn2, list(range(c2)))
    b.conv3 = _conv_subset(b.conv3, in_keep=list(range(c2)))


def dense_r50(amp=True):
    """Pretrained torchvision ResNet-50 (IMAGENET1K_V1, 76.13% top-1)."""
    net = torchvision.models.resnet50(weights="IMAGENET1K_V1")
    return R50(net, amp)


def build_r50(ck, amp=True):
    """Rebuild a (possibly pruned) R50 from a checkpoint dict and load its weights."""
    net = torchvision.models.resnet50(weights=None)
    model = R50(net, amp)
    for b, (c1, c2) in zip(model.blocks(), ck["widths"]):
        if (c1, c2) != (b.conv1.out_channels, b.conv2.out_channels):
            _shrink_block(b, c1, c2)
    model.load_state_dict(ck["state_dict"], strict=True)
    return model


def save_model(model, path, meta):
    atomic_torch_save({"state_dict": model.state_dict(), **model.arch(), **meta}, path)


# ----------------------------------------------------------------------------
# Gating and physical pruning of the bottleneck inner channels
# ----------------------------------------------------------------------------
def r50_units(model):
    return [(k, i) for i in range(len(model.blocks())) for k in ("c1", "c2")]


def decorate_r50(model):
    for b in model.blocks():
        b.bn1 = GatedBN.from_bn(b.bn1)
        b.bn2 = GatedBN.from_bn(b.bn2)
    return model


def undecorate_r50(model):
    for b in model.blocks():
        if isinstance(b.bn1, GatedBN):
            b.bn1 = b.bn1.to_bn()
        if isinstance(b.bn2, GatedBN):
            b.bn2 = b.bn2.to_bn()
    return model


def unit_bn(model, unit):
    kind, i = unit
    b = model.blocks()[i]
    return b.bn1 if kind == "c1" else b.bn2


def unit_size(model, unit):
    bn = unit_bn(model, unit)
    return bn.gate.numel() if isinstance(bn, GatedBN) else bn.num_features


def r50_gates(model):
    return [unit_bn(model, u).gate for u in r50_units(model)]


def prune_unit(model, unit, keep):
    kind, i = unit
    b = model.blocks()[i]
    if kind == "c1":
        b.conv1 = _conv_subset(b.conv1, out_keep=keep)
        b.bn1 = _bn_subset(b.bn1, keep)
        b.conv2 = _conv_subset(b.conv2, in_keep=keep)
    else:
        b.conv2 = _conv_subset(b.conv2, out_keep=keep)
        b.bn2 = _bn_subset(b.bn2, keep)
        b.conv3 = _conv_subset(b.conv3, in_keep=keep)


def r50_macs(model, per_module=False):
    """MACs of one 224x224 image, counted on the actual (pruned) module shapes."""
    macs, hooks = {}, []

    def conv_hook(name):
        def h(m, inp, out):
            k = m.kernel_size[0] * m.kernel_size[1]
            macs[name] = out.shape[1] * out.shape[2] * out.shape[3] * (m.in_channels // m.groups) * k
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
    with torch.no_grad():
        model(torch.zeros(1, 3, 224, 224, device=dev))
    model.train(was)
    for h in hooks:
        h.remove()
    return macs if per_module else sum(macs.values())


def unit_costs(model, units):
    """MACs saved by removing ONE channel of each unit (exact; linear in the channel count)."""
    per = r50_macs(model, per_module=True)
    names = model.block_names()
    costs = []
    for kind, i in units:
        n, b = names[i], model.blocks()[i]
        if kind == "c1":
            costs.append((per[f"{n}.conv1"] + per[f"{n}.conv2"]) / b.conv1.out_channels)
        else:
            costs.append((per[f"{n}.conv2"] + per[f"{n}.conv3"]) / b.conv2.out_channels)
    return costs


@torch.no_grad()
def r50_latency(model, device, batch_size=1, iters=50, warmup=10):
    model.eval()
    x = torch.randint(0, 256, (batch_size, 3, 224, 224), dtype=torch.uint8, device=device)
    for _ in range(warmup):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            model(x)
        e.record()
        torch.cuda.synchronize()
        ms = s.elapsed_time(e) / iters
    else:
        import time
        t0 = time.perf_counter()
        for _ in range(iters):
            model(x)
        ms = (time.perf_counter() - t0) * 1000 / iters
    return {"batch_size": batch_size, "ms_per_batch": ms, "ms_per_image": ms / batch_size}


@torch.no_grad()
def per_sample(logits, y, t=1.0):
    """Per-image confidence, correctness and NLL (for the paired bootstrap)."""
    lp = torch.log_softmax(logits / t, 1)
    conf, pred = lp.exp().max(1)
    return {"conf": conf.numpy().astype(np.float32),
            "correct": (pred == y).numpy().astype(np.uint8),
            "nll": (-lp.gather(1, y[:, None])[:, 0]).numpy().astype(np.float32)}
