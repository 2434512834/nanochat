"""Low-rank adapters for Nanochat dense attention and MLP projections."""

import math
import os
from pathlib import Path
import tempfile

import torch
from torch import nn
from torch.nn import functional as F

from nanochat.attention.dense import CausalSelfAttention, Linear


DEFAULT_TARGETS = ("attn.c_q", "attn.c_v", "attn.c_proj")
TARGETS = (*DEFAULT_TARGETS, "attn.c_k", "mlp.c_fc", "mlp.c_gate", "mlp.c_proj")
QKV = {"attn.c_q", "attn.c_k", "attn.c_v"}


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.a = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device, dtype=torch.float32))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    @property
    def weight(self):
        return self.base.weight

    def forward(self, x):
        base = self.base(x)
        update = F.linear(F.linear(x.to(self.a.dtype), self.a), self.b) * self.scale
        return base + update.to(base.dtype)


def _projections(model, targets, rank, alpha):
    if not isinstance(targets, (tuple, list)) or not targets or any(target not in TARGETS for target in targets):
        raise ValueError("Invalid LoRA target projections")
    if len(set(targets)) != len(targets):
        raise ValueError("Duplicate LoRA target projections")
    if type(rank) is not int or rank < 1 or type(alpha) not in (int, float) or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("LoRA rank and alpha must be positive and finite")
    projections = {}
    for index, block in enumerate(model.transformer.h):
        if type(block.attn) is not CausalSelfAttention:
            raise ValueError("LoRA requires native dense attention")
        if QKV.intersection(targets) and hasattr(block.attn, "_qkv_sources"):
            raise ValueError("Load an unpacked model before attaching QKV LoRA")
        for target in targets:
            name = f"transformer.h.{index}.{target}"
            layer = model.get_submodule(name.rsplit(".", 1)[0])
            projection = getattr(layer, target.rsplit(".", 1)[1], None)
            if type(projection) is not Linear:
                raise ValueError(f"Missing or unsupported native linear projection: {name}")
            if rank > min(projection.in_features, projection.out_features):
                raise ValueError(f"LoRA rank exceeds projection dimensions: {name}")
            projections[name] = projection
    return projections


def _bind(model, projections, rank, alpha, state=None):
    adapters = {name: LoRALinear(layer, rank, alpha) for name, layer in projections.items()}
    if state is not None:
        if not isinstance(state, dict) or state.keys() != adapters.keys():
            raise ValueError("LoRA projection names do not match the base model")
        with torch.no_grad():
            for name, layer in adapters.items():
                pair = state[name]
                if not isinstance(pair, dict) or pair.keys() != {"a", "b"}:
                    raise ValueError(f"Invalid LoRA tensor names: {name}")
                for key, parameter in (("a", layer.a), ("b", layer.b)):
                    tensor = pair[key]
                    if (not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided
                            or tensor.shape != parameter.shape or tensor.dtype != torch.float32
                            or not torch.isfinite(tensor).all()):
                        raise ValueError(f"Invalid LoRA tensor: {name}.{key}")
                    parameter.copy_(tensor)
    model.requires_grad_(False)
    for name, layer in adapters.items():
        model.set_submodule(name, layer, strict=True)
    return adapters


def attach(model, *, rank, alpha, targets=DEFAULT_TARGETS):
    """Freeze the base and attach zero-initialized updates."""
    if any(isinstance(layer, LoRALinear) for layer in model.modules()):
        raise ValueError("LoRA is already attached")
    return _bind(model, _projections(model, targets, rank, alpha), rank, alpha)


def base_binding(metadata):
    return {
        "checkpoint_id": metadata["checkpoint_id"],
        "model_config_sha256": metadata["model_config_sha256"],
        "tokenizer_sha256": metadata["tokenizer"]["sha256"],
    }


def save_adapter(path, adapters, *, metadata, rank, alpha, targets, updates):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {name: {key: getattr(layer, key).detach().cpu() for key in ("a", "b")}
             for name, layer in adapters.items()}
    if not all(torch.isfinite(tensor).all() for pair in state.values() for tensor in pair.values()):
        raise ValueError("Cannot save non-finite LoRA tensors")
    with tempfile.TemporaryDirectory(dir=path.parent) as temporary:
        staged = Path(temporary) / "adapter.pt"
        torch.save(dict(version=1, base=base_binding(metadata), rank=rank, alpha=alpha,
                        targets=list(targets), updates=updates, state=state), staged)
        os.link(staged, path)


def load_adapter(path):
    """Load adapter data on CPU without unpickling custom Python objects."""
    document = torch.load(path, map_location="cpu", weights_only=True)
    fields = {"version", "base", "rank", "alpha", "targets", "state", "updates"}
    if (not isinstance(document, dict) or document.keys() != fields
            or type(document["version"]) is not int or document["version"] != 1
            or type(document["updates"]) is not int or document["updates"] < 1):
        raise ValueError("Invalid or unsupported LoRA adapter")
    return document


def apply_adapter(model, document, metadata):
    if document["base"] != base_binding(metadata):
        raise ValueError("LoRA adapter base checkpoint, model config or tokenizer mismatch")
    if any(isinstance(layer, LoRALinear) for layer in model.modules()):
        raise ValueError("LoRA is already attached")
    rank, alpha = document["rank"], document["alpha"]
    projections = _projections(model, document["targets"], rank, alpha)
    return _bind(model, projections, rank, alpha, document["state"])


@torch.no_grad()
def merge(model):
    """Fold updates in FP32 and restore the original module and checkpoint keys."""
    if model.training:
        raise ValueError("Switch to eval before merging LoRA")
    adapters = {name: layer for name, layer in model.named_modules() if isinstance(layer, LoRALinear)}
    if not adapters:
        raise ValueError("No LoRA adapters to merge")
    merged = {}
    for name, layer in adapters.items():
        if layer.weight.dtype != torch.float32:
            raise ValueError("LoRA merge requires FP32 base weights")
        weight = layer.weight.float() + (layer.b.float() @ layer.a.float()) * layer.scale
        if not torch.isfinite(weight).all():
            raise ValueError(f"Non-finite merged LoRA projection: {name}")
        merged[name] = weight
    for name, layer in adapters.items():
        layer.base.weight.copy_(merged[name])
        model.set_submodule(name, layer.base, strict=True)
