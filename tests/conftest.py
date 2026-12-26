"""Configure cuBLAS before test collection can initialize CUDA."""

import os

# Deterministic CUDA tests share the same cuBLAS handles as earlier tests.
# Setting this in an individual test can be too late.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
