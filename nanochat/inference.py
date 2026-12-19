"""Dedicated generation loader. Never convert a caller-owned or training model."""

from dataclasses import replace
import os

import torch

from nanochat import checkpoint_manager
from nanochat.common import resolve_precision_policy
from nanochat.gpt import Linear


def add_inference_weight_arguments(parser):
    parser.add_argument("--context-validation-report",
                        help="Trusted candidate report bound to this checkpoint, backend and tokenizer")
    parser.add_argument("--inference-context-len", type=int,
                        help="Lower the checkpoint's runtime limit for this process only")
    parser.add_argument("--inference-dtype", choices=("auto", "float32", "bfloat16", "float16"),
                        default=os.getenv("NANOCHAT_INFER_DTYPE"))
    parser.add_argument(
        "--no-resident-weights", dest="resident_weights", action="store_false",
        help="Keep checkpoint Linear weights and cast during forward instead of once on CUDA",
    )


def load_inference_model(source, device, *, resident_weights=True, model_tag=None, step=None,
                         attention_backend=None, allow_unverified_tokenizer=False,
                         inference_context_len=None, inference_dtype=None, context_validation_report=None):
    """Load a fresh eval checkpoint. The only conversion site is inside this loader."""
    precision = resolve_precision_policy(device, inference_dtype or os.getenv("NANOCHAT_INFER_DTYPE"))
    model, tokenizer, meta = checkpoint_manager.load_model(
        source, device, phase="eval", model_tag=model_tag, step=step,
        attention_backend=attention_backend or os.getenv("NANOCHAT_INFER_ATTENTION_BACKEND"),
        precision_policy=precision, allow_unverified_tokenizer=allow_unverified_tokenizer,
    )
    if model.training:
        raise RuntimeError("Inference loader requires an eval model")
    if context_validation_report is not None:
        import json
        from nanochat.context_validation import apply_validation_report
        with open(context_validation_report, encoding="utf-8") as stream:
            model.context_policy = apply_validation_report(model, tokenizer, meta, json.load(stream))
    if inference_context_len is not None:
        if inference_context_len > model.context_policy.runtime_max_len:
            raise ValueError("Inference context exceeds the checkpoint runtime limit")
        model.context_policy = replace(model.context_policy, runtime_max_len=inference_context_len)

    def parameter_bytes():
        return sum(p.numel() * p.element_size() for p in model.parameters())

    before = parameter_bytes()
    converted = []
    dtype = model.compute_dtype
    enabled = (resident_weights and model.cos.is_cuda
               and dtype in (torch.bfloat16, torch.float16))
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
    return model, tokenizer, {**meta, "inference_weights": report}
