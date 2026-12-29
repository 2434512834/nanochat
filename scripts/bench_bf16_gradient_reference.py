"""Measure BF16 LM-head backward error against FP32 and FP64 matmul references."""

import argparse
import json
from pathlib import Path

import torch

from nanochat.attention.dense import _bf16_head_backward
from scripts.cloud_torch24_compat import probe_runtime


def metrics(actual, reference):
    if actual.shape != reference.shape or not actual.numel():
        raise ValueError("BF16 comparison needs equal nonempty tensor shapes")
    actual, reference = actual.detach().double().flatten(), reference.detach().double().flatten()
    nonfinite = {"actual_nan": int(actual.isnan().sum()), "actual_inf": int(actual.isinf().sum()),
                 "reference_nan": int(reference.isnan().sum()), "reference_inf": int(reference.isinf().sum())}
    if any(nonfinite.values()):
        return {**nonfinite, "max_abs": None, "mean_abs": None, "max_relative": None,
                "relative_l2": None, "cosine": None}
    delta = actual - reference
    reference_norm = float(reference.norm())
    actual_norm = float(actual.norm())
    delta_norm = float(delta.norm())
    return {**nonfinite, "max_abs": float(delta.abs().max()),
            "mean_abs": float(delta.abs().mean()),
            "max_relative": float((delta.abs() / reference.abs().clamp_min(1e-6)).max()),
            "relative_l2": delta_norm / reference_norm if reference_norm else (None if delta_norm else 0.0),
            "cosine": float(torch.nn.functional.cosine_similarity(actual, reference, dim=0))
            if actual_norm and reference_norm else None}


def compare_gradient(actual, left, right, original_left, original_right):
    quantized_fp32 = left.float() @ right.float()
    original_fp32 = original_left @ original_right
    quantized_fp64 = left.double() @ right.double()
    original_fp64 = original_left.double() @ original_right.double()
    rounded = quantized_fp64.to(actual.dtype)
    comparisons = {
        "vs_quantized_fp32": metrics(actual, quantized_fp32),
        "vs_original_fp32": metrics(actual, original_fp32),
    }
    diagnostics = {
        "input_quantization": metrics(quantized_fp64, original_fp64),
        "output_rounding": metrics(rounded, quantized_fp64),
        "fp32_reference_accumulation": metrics(quantized_fp32, quantized_fp64),
        "implementation_vs_quantized_fp64": metrics(actual, quantized_fp64),
        "implementation_vs_rounded_fp64": metrics(actual, rounded),
    }
    return comparisons, diagnostics, quantized_fp32


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--output", type=Path, help="Write a new JSON report")
    args = parser.parse_args(argv)
    runtime = probe_runtime()
    if (not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8
            or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("LM-head BF16 reference measurement requires native CUDA BF16")
    torch.manual_seed(2178)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = args.device
    rows, width, vocab = 1024, 64, 1024
    x32 = torch.randn(rows, width, device=device)
    w32 = torch.randn(vocab, width, device=device)
    dy32 = torch.randn(rows, vocab, device=device)
    x, w, dy = x32.bfloat16(), w32.bfloat16(), dy32.bfloat16()
    dx, dw = _bf16_head_backward(dy, x, w, True, True)
    dx_comparisons, dx_diagnostics, quantized_dx = compare_gradient(dx, dy, w, dy32, w32)
    dw_comparisons, dw_diagnostics, quantized_dw = compare_gradient(dw, dy.T, x, dy32.T, x32)
    comparisons = {f"{gradient}_{name}": row for gradient, values in
                   (("dx", dx_comparisons), ("dw", dw_comparisons)) for name, row in values.items()}
    matmul = torch.backends.cuda.matmul
    reduced = matmul.allow_bf16_reduced_precision_reduction
    full_reduction = None
    if reduced:
        matmul.allow_bf16_reduced_precision_reduction = False
        try:
            full_dx, full_dw = _bf16_head_backward(dy, x, w, True, True)
        finally:
            matmul.allow_bf16_reduced_precision_reduction = reduced
        full_reduction = {
            "dx_vs_quantized_fp32": metrics(full_dx, quantized_dx),
            "dw_vs_quantized_fp32": metrics(full_dw, quantized_dw),
            "dx_vs_configured_reduction": metrics(full_dx, dx),
            "dw_vs_configured_reduction": metrics(full_dw, dw),
        }
    result = json.dumps({
        "scope": "bf16_lm_head_backward", "runtime": runtime,
        "torch_version": torch.__version__, "gpu": torch.cuda.get_device_name(),
        "element_relative_denominator_floor": 1e-6,
        "shape": {"rows": rows, "width": width, "vocab": vocab},
        "gradient_dtypes": {"dx": str(dx.dtype), "dw": str(dw.dtype)},
        "matmul": {"float32_precision": torch.get_float32_matmul_precision(),
                   "allow_tf32": matmul.allow_tf32, "allow_bf16_reduced_precision_reduction": reduced},
        **comparisons,
        "fp64_diagnostics": {"dx": dx_diagnostics, "dw": dw_diagnostics},
        "with_bf16_reduced_precision_reduction_disabled": full_reduction,
    }, allow_nan=False)
    if args.output is not None:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(result + "\n")
    print(result)
    measured = [comparisons, dx_diagnostics, dw_diagnostics, full_reduction or {}]
    if any(row["max_abs"] is None for group in measured for row in group.values()):
        raise RuntimeError("LM-head gradient comparison contains nonfinite values")


if __name__ == "__main__":
    main()
