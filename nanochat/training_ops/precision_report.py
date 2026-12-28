"""Report the precision that a training process actually configured."""

import torch

from nanochat.fp8 import Float8Linear


def training_precision_report(policy, model, optimizer, *, fp8_recipe=None, fp8_preflight=None):
    fp8_count = sum(isinstance(layer, Float8Linear) for layer in model.modules())
    if bool(fp8_recipe) != bool(fp8_count):
        raise ValueError("FP8 request and actual Float8Linear count disagree")
    if fp8_recipe and (not fp8_preflight or fp8_preflight.get("converted_layers") != fp8_count):
        raise ValueError("FP8 preflight did not validate every converted Linear layer")
    if policy.device.type == "cuda":
        capability = list(torch.cuda.get_device_capability(policy.device))
    else:
        capability = None
    configured = []
    for group in optimizer.param_groups:
        if group["kind"] == "adamw":
            configured.append({"kind": "adamw", "state_dtype": group.get("state_dtype", "param")})
        else:
            configured.append({"kind": group["kind"], "state_dtype": "param",
                               "bf16_muon_arithmetic": bool(group.get("use_bf16", False))})
    actual = sorted({str(value.dtype) for slot in optimizer.state.values()
                     for value in slot.values() if isinstance(value, torch.Tensor)})
    return {
        **policy.as_dict(),
        "fp8_enabled": bool(fp8_recipe),
        "fp8_recipe": fp8_recipe,
        "embedding_precision": model.config.embedding_precision,
        "optimizer_state_dtype": configured,
        "observed_optimizer_state_dtypes": actual,
        "hardware_capability": capability,
        "actual_linear_fp8_count": fp8_count,
        "evaluation_compute_dtype": "bfloat16" if fp8_recipe else policy.dtype_name,
    }


def validate_precision_report(saved, current):
    """Reject changes to a checkpoint's observed execution contract."""
    if saved is None:
        return  # Older checkpoints are checked by their existing precision fields.
    fields = ("precision_policy_version", "compute_dtype", "fp32_matmul_mode", "fp8_enabled",
              "fp8_recipe", "embedding_precision", "optimizer_state_dtype",
              "hardware_capability", "actual_linear_fp8_count", "evaluation_compute_dtype")
    if any(saved.get(key) != current[key] for key in fields):
        raise ValueError("Training precision report differs from checkpoint")
