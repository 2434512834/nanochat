"""Dedicated generation loader. Never convert a caller-owned or training model."""

import argparse
from dataclasses import replace
import os

import torch

from nanochat import checkpoint_manager
from nanochat.attention.config import QSA_DEFAULTS, QSA_INDEX_BACKENDS, QSA_INFERENCE_BACKENDS
from nanochat.attention_common import CausalSelfAttention
from nanochat.common import resolve_precision_policy
from nanochat.gpt import Linear, TiedOutput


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
    parser.add_argument("--moe-skip-empty", action="store_true",
                        help="Skip local unrouted experts during inference without gradients")
    qsa = parser.add_argument_group("QSA inference execution", "Omitted options inherit the checkpoint.")
    qsa.add_argument("--qsa-attention-backend", choices=QSA_INFERENCE_BACKENDS,
                     help="Override the saved QSA backend. Triton and FlashInfer are experimental.")
    qsa.add_argument("--qsa-index-backend", choices=QSA_INDEX_BACKENDS)
    qsa.add_argument("--qsa-index-tile", type=int)
    for name, default in QSA_DEFAULTS.items():
        if isinstance(default, bool):
            qsa.add_argument("--" + name.replace("_", "-"), action=argparse.BooleanOptionalAction)
    cache = parser.add_argument_group("Inference cache")
    cache.add_argument("--qsa-paged-cache", action=argparse.BooleanOptionalAction,
                       help="Page QSA KV and index storage during generation (off for new checkpoints)")


def qsa_inference_overrides(args):
    return {name: value for name in (*QSA_DEFAULTS, "qsa_paged_cache")
            if (value := getattr(args, name, None)) is not None}


def load_inference_model(source, device, *, resident_weights=True, model_tag=None, step=None,
                         attention_backend=None, qsa_overrides=None,
                         inference_context_len=None, inference_dtype=None, context_validation_report=None,
                         moe_skip_empty=False, prepack_qkv=False,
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
    if moe_skip_empty:
        from nanochat.training_routes.experts import SparseExperts
        if not model.config.experts:
            raise ValueError("Skipping empty experts requires an MoE checkpoint")
        for layer in model.modules():
            if isinstance(layer, SparseExperts):
                layer.skip_empty_inference = True
    converted = []
    dtype = model.compute_dtype
    enabled = (resident_weights and model.cos.is_cuda
               and dtype == torch.bfloat16)
    if enabled:
        if model.cos.dtype != model.rotary_dtype or model.sin.dtype != model.rotary_dtype:
            raise RuntimeError("Rotary dtype does not match inference compute dtype")
        for name, layer in model.named_modules():
            if isinstance(layer, Linear) and not isinstance(layer, TiedOutput) and layer.weight.dtype != dtype:
                layer.to(dtype=dtype)
                converted.append(name)
    report = {
        "enabled": enabled,
        "compute_dtype": str(dtype),
        "converted_layers": converted,
        "embedding_weight_dtype": str(model.transformer.wte.weight.dtype),
        "lm_head_weight_dtype": str(model.lm_head.weight.dtype),
        "lm_head_tied": isinstance(model.lm_head, TiedOutput),
        "attention_backend": model.attention_backend,
        "attention_backend_evidence": "configured_path",
        "parameter_bytes_before": before,
        "parameter_bytes_after": parameter_bytes(),
    }
    if moe_skip_empty:
        report["moe_skip_empty"] = True
    if prepack_qkv:
        layers = [b.attn for b in model.transformer.h]
        if not layers or any(type(a) is not CausalSelfAttention for a in layers):
            raise ValueError("QKV prepacking requires native dense MHA, GQA or MQA throughout")
        report["prepacked_qkv_bytes"] = sum(a.prepack_inference_qkv(dtype) for a in layers)
        report["prepacked_qkv_layers"] = len(layers)
    return model, tokenizer, {**meta, "inference_weights": report}
