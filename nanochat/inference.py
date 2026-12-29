"""Dedicated generation loader. Never convert a caller-owned or training model."""

from dataclasses import replace
import os

import torch

from nanochat import checkpoint_manager
from nanochat.attention_common import CausalSelfAttention
from nanochat.common import resolve_precision_policy
from nanochat.gpt import Linear
from nanochat.mx_quant import PackedMXLinear, pack_inference_weights


def add_inference_weight_arguments(parser):
    parser.add_argument("--diagnostic-checkpoint", action="store_true",
                        help="Inspect an unpublished checkpoint at an explicit model tag and step")
    parser.add_argument("--checkpoint-id", help="Require the selected checkpoint to have this ID")
    parser.add_argument("--prepack-qkv", action="store_true",
                        help="Cache a combined QKV projection for native dense generation (extra memory)")
    parser.add_argument("--context-validation-report",
                        help="Trusted candidate report bound to this checkpoint, backend and tokenizer")
    parser.add_argument("--inference-context-len", type=int,
                        help="Lower the checkpoint's runtime limit for this process only")
    parser.add_argument("--inference-dtype", choices=("auto", "float32", "bfloat16"),
                        default=os.getenv("NANOCHAT_INFER_DTYPE"))
    parser.add_argument(
        "--no-resident-weights", dest="resident_weights", action="store_false",
        help="Keep checkpoint Linear weights and cast during forward instead of once on CUDA",
    )
    parser.add_argument("--packed-mx", action="store_true",
                        help="Use packed MXFP4 FFN weights on an MX-QAT checkpoint")
    parser.add_argument("--moe-skip-empty", action="store_true",
                        help="Skip local unrouted experts during inference without gradients")


def load_inference_model(source, device, *, resident_weights=True, model_tag=None, step=None,
                         attention_backend=None, qsa_overrides=None,
                         inference_context_len=None, inference_dtype=None, context_validation_report=None,
                         packed_mx=False, moe_skip_empty=False, prepack_qkv=False,
                         diagnostic_checkpoint=False, checkpoint_id=None):
    """Load a fresh eval checkpoint. The only conversion site is inside this loader."""
    precision = resolve_precision_policy(device, inference_dtype or os.getenv("NANOCHAT_INFER_DTYPE", "auto"))
    model, tokenizer, meta = checkpoint_manager.load_model(
        source, device, phase="eval", model_tag=model_tag, step=step,
        purpose="diagnostic" if diagnostic_checkpoint else "inference", checkpoint_id=checkpoint_id,
        attention_backend=attention_backend or os.getenv("NANOCHAT_INFER_ATTENTION_BACKEND"),
        precision_policy=precision,
        **({"qsa_overrides": qsa_overrides} if qsa_overrides else {}),
    )
    if diagnostic_checkpoint:
        checkpoint_manager.log0(f"Diagnostic inference from {meta['checkpoint_dir']} step {meta['step']}")
    if model.training:
        raise RuntimeError("Inference loader requires an eval model")
    if prepack_qkv and not resident_weights:
        raise ValueError("QKV prepacking conflicts with --no-resident-weights")
    if context_validation_report is not None:
        import json
        from eval.context_validation import apply_validation_report
        with open(context_validation_report, encoding="utf-8") as stream:
            model.context_policy = apply_validation_report(model, tokenizer, meta, json.load(stream))
    if inference_context_len is not None:
        if inference_context_len > model.context_policy.runtime_max_len:
            raise ValueError("Inference context exceeds the checkpoint runtime limit")
        model.context_policy = replace(model.context_policy, runtime_max_len=inference_context_len)

    def parameter_bytes():
        return sum(p.numel() * p.element_size() for p in model.parameters())

    before = parameter_bytes()
    if packed_mx and not model.config.mx_qat:
        raise ValueError("Packed MX weights require an MX-QAT checkpoint")
    packed_layers = pack_inference_weights(model) if packed_mx else []
    if moe_skip_empty:
        from nanochat.training_routes.experts import SparseExperts
        if not model.config.experts:
            raise ValueError("Skipping empty experts requires an MoE checkpoint")
        for layer in model.modules():
            if isinstance(layer, SparseExperts):
                layer.skip_empty_inference = True
    packed_bytes = sum(buffer.numel() * buffer.element_size()
                       for layer in model.modules() if isinstance(layer, PackedMXLinear)
                       for buffer in layer.buffers())
    converted = []
    dtype = model.compute_dtype
    enabled = (resident_weights and model.cos.is_cuda
               and dtype == torch.bfloat16)
    if enabled:
        if model.cos.dtype != dtype or model.sin.dtype != dtype:
            raise RuntimeError("Rotary dtype does not match inference compute dtype")
        for name, layer in model.named_modules():
            if isinstance(layer, Linear) and layer.weight.dtype != dtype:
                layer.to(dtype=dtype)
                converted.append(name)
    report = {
        "enabled": enabled,
        "compute_dtype": str(dtype),
        "converted_layers": converted,
        "parameter_bytes_before": before,
        "parameter_bytes_after": parameter_bytes(),
    }
    if packed_layers:
        report.update(mx_packed_layers=packed_layers, mx_packed_buffer_bytes=packed_bytes)
    if moe_skip_empty:
        report["moe_skip_empty"] = True
    if prepack_qkv:
        layers = [b.attn for b in model.transformer.h]
        if not layers or any(type(a) is not CausalSelfAttention for a in layers):
            raise ValueError("QKV prepacking requires native dense MHA, GQA or MQA throughout")
        report["prepacked_qkv_bytes"] = sum(a.prepack_inference_qkv(dtype) for a in layers)
        report["prepacked_qkv_layers"] = len(layers)
    return model, tokenizer, {**meta, "inference_weights": report}
