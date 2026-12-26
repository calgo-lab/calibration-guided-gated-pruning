"""
Vision Transformers (ViT-B/16 by default; also DeiT-Small / DeiT-Tiny) with
Gate-Decorator-style structured pruning.

Prunable units (all physically removable; the residual stream keeps its width D):
  ('attn_in', i) : which embedding dims of block i feed attention (qkv input dims),
                   gated on the output of norm1  -> gate := LN weight (like gated BN)
  ('mlp_in',  i) : which embedding dims feed the MLP (fc1 input dims), gated on norm2
  ('mid',     i) : MLP hidden neurons (fc1 outputs / fc2 inputs), gate init 1
                   (GD paper App. B: gate inserted where no norm layer exists)
  ('fin', None)  : which dims feed the classifier, gated on the final norm

Gated LayerNorm (analogue of the GD paper's gated BN): LayerNorm statistics are
computed over all D dims, then the selected dims are kept and
    plain : y = w * x_hat + b
    gated : y = w * (x_hat + b'),  b' = clamp(b / w, -10, 10)   (w = gate phi)
The same tensors are reused; only the meaning of the bias changes.

Pretrained weights from timm (state-dict names match timm):
  large -> vit_large_patch16_224  (D=1024, 24 blocks, 16 heads, MLP 4096)
  base  -> vit_base_patch16_224   (D=768, 12 heads, MLP 3072)

Activation checkpointing (recompute each block in the backward pass) is switched on
automatically for D >= 1024 (ViT-L), so ViT-L trains with the same batch size (128) as
ViT-B on a 32 GB V100 (~1.3x compute). Override: environment VIT_GRAD_CKPT=0 / 1.
VIT_SDPA=0 uses plain attention (softmax(QK^T)V) instead of torch's fused
scaled_dot_product_attention (same result; for CUDA kernel errors on older GPUs/torch).
  small -> deit_small_patch16_224 (D=384, 6 heads, MLP 1536)
  tiny  -> deit_tiny_patch16_224  (D=192, 3 heads, MLP 768)
"""
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Subset

from common import _load_splits, _worker_init

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

ARCHS = {
    "large": ("vit_large_patch16_224", dict(dim=1024, depth=24, heads=16, mlp=4096)),
    "base": ("vit_base_patch16_224", dict(dim=768, depth=12, heads=12, mlp=3072)),
    "small": ("deit_small_patch16_224", dict(dim=384, depth=12, heads=6, mlp=1536)),
    "tiny": ("deit_tiny_patch16_224", dict(dim=192, depth=12, heads=3, mlp=768)),
}


def amp_ctx(enabled):
    """fp16 autocast (V100 has fp16 tensor cores, no bf16)."""
    return torch.autocast("cuda", dtype=torch.float16, enabled=enabled)


# ----------------------------------------------------------------------------
# Data: same 45k/5k split as the CNN pipeline (same seed -> same val images)
# ----------------------------------------------------------------------------
def get_vit_loaders(dataset, root, seed, batch_size=128, val_size=5000, num_workers=8,
                    subset=None, source="hf", img_size=224):
    """Images stay 32x32 in the loader (small batches, little shared memory / CPU);
    the model upsamples to 224x224 and normalises on the GPU (see ViT.preprocess).
    Random crop with 4-pixel padding at 32x32 == 28-pixel padding at 224x224."""
    train_tf = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(), T.ToTensor()])
    test_tf = T.ToTensor()
    train_aug, train_plain, test = _load_splits(dataset, root, source, train_tf, test_tf, False)
    perm = torch.randperm(len(train_aug), generator=torch.Generator().manual_seed(seed)).tolist()
    val_idx, tr_idx = perm[:val_size], perm[val_size:]
    if subset:
        tr_idx, val_idx = tr_idx[:subset], val_idx[:max(subset // 5, 64)]
        test = Subset(test, list(range(max(subset // 5, 64))))
    g = torch.Generator().manual_seed(seed)
    kw = dict(num_workers=num_workers, pin_memory=torch.cuda.is_available(),
              worker_init_fn=_worker_init, persistent_workers=num_workers > 0)
    train = DataLoader(Subset(train_aug, tr_idx), batch_size=batch_size, shuffle=True,
                       drop_last=True, generator=g, **kw)
    val = DataLoader(Subset(train_plain, val_idx), batch_size=256, shuffle=False, **kw)
    tst = DataLoader(test, batch_size=256, shuffle=False, **kw)
    return train, val, tst


# ----------------------------------------------------------------------------
# Modules
# ----------------------------------------------------------------------------
class SelectLN(nn.Module):
    """LayerNorm over the full width D, then keep `idx` dims, then affine (plain or gated)."""

    def __init__(self, dim, n_out=None, eps=1e-6):
        super().__init__()
        n_out = dim if n_out is None else n_out
        self.dim, self.eps, self.gated = dim, eps, False
        self.register_buffer("idx", torch.arange(n_out) if n_out == dim
                             else torch.zeros(n_out, dtype=torch.long))
        self.weight = nn.Parameter(torch.ones(n_out))
        self.bias = nn.Parameter(torch.zeros(n_out))

    def forward(self, x):
        x = F.layer_norm(x, (self.dim,), eps=self.eps)
        if self.idx.numel() != self.dim:
            x = x.index_select(-1, self.idx)
        if self.gated:
            return self.weight * (x + self.bias)
        return self.weight * x + self.bias

    @property
    def gate(self):
        return self.weight

    def set_gated(self, gated: bool):
        with torch.no_grad():
            if gated and not self.gated:
                self.bias.copy_(torch.clamp(self.bias / self.weight, -10, 10))
            elif not gated and self.gated:
                self.bias.mul_(self.weight)
        self.gated = gated

    def size(self):
        return self.weight.numel()


class MidGate(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.gate = nn.Parameter(torch.ones(n))

    def forward(self, x):
        return x * self.gate


class Attention(nn.Module):
    def __init__(self, dim, heads, d_in=None):
        super().__init__()
        d_in = dim if d_in is None else d_in
        self.heads, self.dim = heads, dim
        self.qkv = nn.Linear(d_in, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.last_attn_macs = 0

    def forward(self, x):
        B, N, _ = x.shape
        hd = self.dim // self.heads
        q, k, v = self.qkv(x).reshape(B, N, 3, self.heads, hd).permute(2, 0, 3, 1, 4)
        if hasattr(F, "scaled_dot_product_attention") and os.environ.get("VIT_SDPA", "1") != "0":
            out = F.scaled_dot_product_attention(q, k, v)
        else:
            a = (q @ k.transpose(-2, -1)) * hd ** -0.5
            out = a.softmax(-1) @ v
        self.last_attn_macs = 2 * N * N * self.dim  # QK^T and AV, per sample
        return self.proj(out.transpose(1, 2).reshape(B, N, self.dim))


class Mlp(nn.Module):
    def __init__(self, dim, hidden, d_in=None):
        super().__init__()
        d_in = dim if d_in is None else d_in
        self.fc1 = nn.Linear(d_in, hidden)
        self.act = nn.GELU()
        self.gate = MidGate(hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(self.gate(self.act(self.fc1(x))))


class Block(nn.Module):
    def __init__(self, dim, heads, hidden, n_attn_in=None, n_mlp_in=None):
        super().__init__()
        self.norm1 = SelectLN(dim, n_attn_in)
        self.attn = Attention(dim, heads, n_attn_in)
        self.norm2 = SelectLN(dim, n_mlp_in)
        self.mlp = Mlp(dim, hidden, n_mlp_in)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class PatchEmbed(nn.Module):
    def __init__(self, dim, patch=16):
        super().__init__()
        self.proj = nn.Conv2d(3, dim, patch, patch)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class ViT(nn.Module):
    """ViT-B/16 by default (dim 768, depth 12, heads 12, mlp 3072, patch 16, 224)."""

    def __init__(self, num_classes=10, dim=768, depth=12, heads=12, mlp=3072, img_size=224,
                 patch=16, hiddens=None, attn_ins=None, mlp_ins=None, n_fin=None,
                 mean=IMAGENET_MEAN, std=IMAGENET_STD, name="vit_base_patch16_224"):
        super().__init__()
        self.cfg = dict(dim=dim, depth=depth, heads=heads, mlp=mlp, img_size=img_size,
                        patch=patch, num_classes=num_classes, mean=tuple(mean), std=tuple(std),
                        name=name)
        hiddens = hiddens or [mlp] * depth
        attn_ins = attn_ins or [dim] * depth
        mlp_ins = mlp_ins or [dim] * depth
        self.patch_embed = PatchEmbed(dim, patch)
        n_tok = (img_size // patch) ** 2 + 1
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n_tok, dim))
        self.blocks = nn.ModuleList([Block(dim, heads, hiddens[i], attn_ins[i], mlp_ins[i])
                                     for i in range(depth)])
        self.norm = SelectLN(dim, n_fin)
        self.head = nn.Linear(dim if n_fin is None else n_fin, num_classes)
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)
        env = os.environ.get("VIT_GRAD_CKPT")
        self.grad_ckpt = (env == "1") if env in ("0", "1") else dim >= 1024  # not saved in cfg

    def preprocess(self, x):
        """Upsample (bilinear) to the model resolution and apply ImageNet normalisation.
        Inputs are raw [0, 1] images of any size (32x32 CIFAR in this pipeline)."""
        size = self.cfg["img_size"]
        if x.shape[-1] != size or x.shape[-2] != size:
            x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
        return (x - self.mean) / self.std

    def forward(self, x):
        x = self.patch_embed(self.preprocess(x))
        x = torch.cat([self.cls_token.expand(x.shape[0], -1, -1), x], dim=1) + self.pos_embed
        use_ckpt = getattr(self, "grad_ckpt", False) and self.training and torch.is_grad_enabled()
        for b in self.blocks:
            x = checkpoint(b, x, use_reentrant=False) if use_ckpt else b(x)
        return self.head(self.norm(x[:, 0]))

    def arch(self):
        return {"vit_cfg": self.cfg,
                "hiddens": [b.mlp.fc1.out_features for b in self.blocks],
                "attn_ins": [b.attn.qkv.in_features for b in self.blocks],
                "mlp_ins": [b.mlp.fc1.in_features for b in self.blocks],
                "n_fin": self.head.in_features}


def build_vit(ck):
    a = ck
    m = ViT(**a["vit_cfg"], hiddens=a.get("hiddens"), attn_ins=a.get("attn_ins"),
            mlp_ins=a.get("mlp_ins"), n_fin=a.get("n_fin"))
    m.load_state_dict(ck["state_dict"])
    return m


def vit_from_timm(num_classes, arch="base"):
    """Load ImageNet-pretrained weights from timm into our ViT (new classifier head).
    Input normalisation (mean/std) is taken from the timm pretrained config."""
    import timm  # pip install timm
    name, dims = ARCHS[arch]
    src_model = timm.create_model(name, pretrained=True, num_classes=num_classes)
    pc = getattr(src_model, "pretrained_cfg", None) or getattr(src_model, "default_cfg", {}) or {}
    mean, std = tuple(pc.get("mean", IMAGENET_MEAN)), tuple(pc.get("std", IMAGENET_STD))
    src = src_model.state_dict()
    model = ViT(num_classes=num_classes, mean=mean, std=std, name=name, **dims)
    own = model.state_dict()
    loaded = []
    for k, v in src.items():
        if k in own and own[k].shape == v.shape and not k.startswith("head."):
            own[k] = v
            loaded.append(k)
    model.load_state_dict(own)
    expected = [k for k in own if not (k.startswith("head.") or k.endswith(".idx")
                                       or k.endswith("gate.gate"))]
    missing = [k for k in expected if k not in loaded]
    if missing:
        raise RuntimeError(f"timm weights did not cover: {missing[:10]} ...")
    print(f"loaded {name} (dim {dims['dim']}, heads {dims['heads']}), mean {mean}, std {std}")
    return model


# ----------------------------------------------------------------------------
# Gating, units, physical pruning
# ----------------------------------------------------------------------------
def decorate_vit(model):
    for b in model.blocks:
        b.norm1.set_gated(True)
        b.norm2.set_gated(True)
    model.norm.set_gated(True)
    return model


def undecorate_vit(model):
    for b in model.blocks:
        b.norm1.set_gated(False)
        b.norm2.set_gated(False)
    model.norm.set_gated(False)
    return model


def vit_units(model):
    units = []
    for i in range(len(model.blocks)):
        units += [("attn_in", i), ("mlp_in", i), ("mid", i)]
    return units + [("fin", None)]


def unit_gate(model, unit):
    kind, i = unit
    if kind == "fin":
        return model.norm.gate
    b = model.blocks[i]
    return {"attn_in": b.norm1.gate, "mlp_in": b.norm2.gate, "mid": b.mlp.gate.gate}[kind]


def vit_gates(model):
    return [unit_gate(model, u) for u in vit_units(model)]


def vit_unit_size(model, unit):
    return unit_gate(model, unit).numel()


def _linear_subset(old, keep_in=None, keep_out=None):
    w, b = old.weight.data, old.bias.data if old.bias is not None else None
    if keep_out is not None:
        w = w[keep_out]
        b = b[keep_out] if b is not None else None
    if keep_in is not None:
        w = w[:, keep_in]
    new = nn.Linear(w.shape[1], w.shape[0], bias=b is not None).to(w.device)
    new.weight.data.copy_(w)
    if b is not None:
        new.bias.data.copy_(b)
    return new


@torch.no_grad()
def _ln_subset(ln, keep):
    ln.idx = ln.idx[keep]
    ln.weight = nn.Parameter(ln.weight.data[keep].clone())
    ln.bias = nn.Parameter(ln.bias.data[keep].clone())


@torch.no_grad()
def vit_prune_unit(model, unit, keep):
    kind, i = unit
    dev = model.head.weight.device
    keep = torch.as_tensor(keep, dtype=torch.long, device=dev)
    if kind == "fin":
        _ln_subset(model.norm, keep)
        model.head = _linear_subset(model.head, keep_in=keep)
        return
    b = model.blocks[i]
    if kind == "attn_in":
        _ln_subset(b.norm1, keep)
        b.attn.qkv = _linear_subset(b.attn.qkv, keep_in=keep)
    elif kind == "mlp_in":
        _ln_subset(b.norm2, keep)
        b.mlp.fc1 = _linear_subset(b.mlp.fc1, keep_in=keep)
    else:  # mid
        b.mlp.fc1 = _linear_subset(b.mlp.fc1, keep_out=keep)
        b.mlp.gate.gate = nn.Parameter(b.mlp.gate.gate.data[keep].clone())
        b.mlp.fc2 = _linear_subset(b.mlp.fc2, keep_in=keep)


# ----------------------------------------------------------------------------
# MACs: Linear and Conv2d on real shapes + attention matmuls (QK^T, AV)
# ----------------------------------------------------------------------------
@torch.no_grad()
def vit_count_macs(model, per_module=False):
    macs, hooks = {}, []
    img = model.cfg["img_size"]

    def lin_hook(name):
        def h(m, inp, out):
            macs[name] = (inp[0].numel() // inp[0].shape[0] // m.in_features) * m.in_features * m.out_features
        return h

    def conv_hook(name):
        def h(m, inp, out):
            macs[name] = out.numel() // out.shape[0] * m.in_channels * m.kernel_size[0] * m.kernel_size[1]
        return h

    for name, m in model.named_modules():
        if isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(lin_hook(name)))
        elif isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook(name)))
    was = model.training
    model.eval()
    model(torch.zeros(1, 3, img, img, device=model.head.weight.device))
    model.train(was)
    for h in hooks:
        h.remove()
    for i, b in enumerate(model.blocks):
        macs[f"blocks.{i}.attn.matmul"] = b.attn.last_attn_macs
    return macs if per_module else sum(macs.values())


def vit_unit_costs(model, units):
    per = vit_count_macs(model, per_module=True)
    costs = []
    for kind, i in units:
        if kind == "fin":
            costs.append(per["head"] / model.head.in_features)
        elif kind == "attn_in":
            costs.append(per[f"blocks.{i}.attn.qkv"] / model.blocks[i].attn.qkv.in_features)
        elif kind == "mlp_in":
            costs.append(per[f"blocks.{i}.mlp.fc1"] / model.blocks[i].mlp.fc1.in_features)
        else:
            h = model.blocks[i].mlp.fc1.out_features
            costs.append((per[f"blocks.{i}.mlp.fc1"] + per[f"blocks.{i}.mlp.fc2"]) / h)
    return costs


@torch.no_grad()
def vit_latency(model, device, batch_size=1, iters=50, warmup=10):
    model.eval()
    img = model.cfg["img_size"]
    x = torch.randn(batch_size, 3, img, img, device=device)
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
