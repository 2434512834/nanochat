"""Measure BF16 LM-head backward error against FP32 matmul references."""

import json

import torch

from scripts import accept_real_long_context  # noqa: F401, old runtime compatibility
from nanochat.attention.dense import _bf16_head_backward


def metrics(actual, reference):
    actual, reference = actual.float().flatten(), reference.float().flatten()
    delta = actual - reference
    return {"max_abs": float(delta.abs().max()),
            "mean_abs": float(delta.abs().mean()),
            "max_relative": float((delta.abs() / reference.abs().clamp_min(1e-6)).max()),
            "relative_l2": float(delta.norm() / reference.norm().clamp_min(1e-12)),
            "cosine": float(torch.nn.functional.cosine_similarity(actual, reference, dim=0))}


def main():
    torch.manual_seed(2178)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = "cuda"
    rows, width, vocab = 1024, 64, 1024
    x32 = torch.randn(rows, width, device=device)
    w32 = torch.randn(vocab, width, device=device)
    dy32 = torch.randn(rows, vocab, device=device)
    x, w, dy = x32.bfloat16(), w32.bfloat16(), dy32.bfloat16()
    dx, dw = _bf16_head_backward(dy, x, w, True, True)
    quantized_dx = dy.float() @ w.float()
    quantized_dw = dy.float().T @ x.float()
    original_dx = dy32 @ w32
    original_dw = dy32.T @ x32
    print(json.dumps({
        "torch_version": torch.__version__, "gpu": torch.cuda.get_device_name(),
        "shape": {"rows": rows, "width": width, "vocab": vocab},
        "dx_vs_quantized_fp32": metrics(dx, quantized_dx),
        "dw_vs_quantized_fp32": metrics(dw, quantized_dw),
        "dx_vs_original_fp32": metrics(dx, original_dx),
        "dw_vs_original_fp32": metrics(dw, original_dw),
    }))


if __name__ == "__main__":
    main()
