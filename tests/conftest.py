"""Configure cuBLAS before test collection can initialize CUDA."""

import os
import sys

import pytest

# Deterministic CUDA tests share the same cuBLAS handles as earlier tests.
# Setting this in an individual test can be too late.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


@pytest.fixture
def fresh_compilation_cache():
    """Isolate a compile test from specializations cached by unrelated tests."""
    import torch

    torch.compiler.reset()
    try:
        yield
    finally:
        torch.compiler.reset()


@pytest.fixture(autouse=True)
def restore_torch_precision_policy():
    """A checkpoint load can change process-wide precision for later tests."""
    torch = sys.modules.get("torch")
    if torch is None:
        yield
        return
    precision = torch.get_float32_matmul_precision()
    cudnn_tf32 = torch.backends.cudnn.allow_tf32
    deterministic = torch.get_deterministic_debug_mode()
    cudnn_deterministic = torch.backends.cudnn.deterministic
    cudnn_benchmark = torch.backends.cudnn.benchmark
    try:
        yield
    finally:
        if torch.get_float32_matmul_precision() != precision:
            torch.set_float32_matmul_precision(precision)
        if torch.backends.cudnn.allow_tf32 != cudnn_tf32:
            torch.backends.cudnn.allow_tf32 = cudnn_tf32
        if torch.get_deterministic_debug_mode() != deterministic:
            torch.set_deterministic_debug_mode(deterministic)
        torch.backends.cudnn.deterministic = cudnn_deterministic
        torch.backends.cudnn.benchmark = cudnn_benchmark
