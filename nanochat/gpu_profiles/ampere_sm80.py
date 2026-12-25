"""Shared single-GPU optimization policy for A100 and A800 (SM 8.0)."""

from .schema import Optimizations, Profile


SM80_DEVICES = ("a100", "a800")
DSA_BACKENDS = ("standard", "torch")
DEFAULT_DSA_BACKEND = "torch"


SM80_OPTIMIZATIONS = Optimizations(
    grouped_gemm=True, moe_fusion=True, fused_ce=False,
    cuda_graph=False, compile_projection=False,
    compile_rmsnorm=False, tune_gemm=True,
)


def profile(name):
    return Profile(name, "Ampere", "production", (8, 0), 16, "fa2", False,
                   optimizations=SM80_OPTIMIZATIONS,
                   tiles=((64, 64), (64, 128), (128, 64), (128, 128)))
