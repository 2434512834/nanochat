"""Explicit offline Qwen3 adapter for the native PTQ codec and Packed operator."""

from dataclasses import replace
import math
import torch
from . import QuantizationConfig
from .linear import Packed
from .ptq import transform
from nanochat.qwen_inference import _projection_inputs

MODES = (
    "bf16",
    "w4",
    "fused",
    "w8",
    "native",
    "nf4",
    "e4m3",
    "mx_fp4",
    "awq",
    "smoothquant",
    "mixed",
    "gptq",
)


def config(mode, group):
    if mode not in MODES or mode == "bf16":
        raise ValueError("Expected a PTQ mode")
    native = mode in ("native", "smoothquant")
    weight = {"w8": "int8", "nf4": "nf4", "e4m3": "e4m3", "mx_fp4": "mx_fp4"}.get(
        mode, "int8" if native else "int4"
    )
    return QuantizationConfig(
        enabled=True,
        method=mode if mode in ("awq", "smoothquant", "gptq") else "rtn",
        compute_dtype="bfloat16",
        weight_dtype=weight,
        group_size=group,
        activation_dtype="int8" if native else "none",
        granularity="channel" if native else "block" if mode == "mx_fp4" else "group",
        backend="native"
        if native
        else "fused"
        if mode in ("fused", "mixed")
        else "reference",
    )


def projection_names(cfg):
    return [
        f"layers.{i}.{kind}.{p}_proj"
        for i in range(cfg.num_hidden_layers)
        for kind, projections in (
            ("self_attn", ("q", "k", "v", "o")),
            ("mlp", ("gate", "up", "down")),
        )
        for p in projections
    ]


@torch.no_grad()
def convert_qwen(model, mode, group=32, calibration=None, *, max_error=None):
    """Mutate a private eval model only. Discard it if conversion fails."""
    if (
        model.training
        or model.config.model_type != "qwen3"
        or getattr(model, "is_quantized", False)
        or getattr(model, "peft_config", None)
    ):
        raise ValueError("Expected an unquantized Qwen3 eval copy")
    if max_error is not None and (
        not math.isfinite(max_error) or max_error < 0 or calibration is None
    ):
        raise ValueError(
            "Expected calibration tokens and a finite nonnegative threshold"
        )
    policy = config(mode, group)
    names = projection_names(model.config)
    owners = {}
    for _, parameter in model.named_parameters(remove_duplicate=False):
        ptr = parameter.untyped_storage().data_ptr()
        owners[ptr] = owners.get(ptr, 0) + 1
    for name in names:
        layer = model.model.get_submodule(name)
        if (
            type(layer) is not torch.nn.Linear
            or layer.bias is not None
            or layer.weight.dtype != torch.bfloat16
            or owners[layer.weight.untyped_storage().data_ptr()] != 1
        ):
            raise ValueError(f"Unsupported or shared Qwen projection {name}")
        if mode == "gptq" and layer.in_features > policy.max_hessian_width:
            raise ValueError("Hessian budget exceeded")
    inputs = (
        _projection_inputs(model, calibration)
        if policy.method != "rtn" or max_error is not None
        else {}
    )
    report = {}
    for name in names:
        c = policy
        if mode == "mixed" and ".self_attn." in name:
            c = replace(c, weight_dtype="int8", backend="reference")
        layer = model.model.get_submodule(name)
        w = layer.weight.detach().float()
        x = inputs.pop(name).reshape(-1, w.size(1)).float() if inputs else None
        codes, d, stats = transform(w, c, x)
        op = Packed(c, w.size(1), codes, d).eval()
        delta = op.unpack() / (d if d is not None else 1) - w
        stats.update(
            relative_l2=(delta.norm() / w.norm().clamp_min(1e-30)).item(),
            elements=w.numel(),
            weight=c.weight_dtype,
            packed=op.codes.nbytes,
            scale=op.scales.nbytes,
            divisor=0 if d is None else d.nbytes,
            zero=0 if op.zeros is None else op.zeros.nbytes,
        )
        report[name] = stats
        if max_error is not None:
            sample = x.to(layer.weight.dtype)
            reference = layer(sample).float()
            err = (
                (op(sample).float() - reference).norm()
                / reference.norm().clamp_min(1e-12)
            ).item()
            if not math.isfinite(err):
                raise FloatingPointError(name)
            stats.update(output_error=err, retained_bf16=err > max_error)
            if err > max_error:
                continue
        model.model.set_submodule(name, op)
    return report
