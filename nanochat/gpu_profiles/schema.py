from dataclasses import dataclass


@dataclass(frozen=True)
class Optimizations:
    grouped_gemm: bool
    moe_fusion: bool
    fused_ce: bool
    cuda_graph: bool
    compile_projection: bool
    compile_rmsnorm: bool
    tune_gemm: bool


@dataclass(frozen=True)
class Profile:
    name: str
    family: str
    purpose: str
    sm: tuple[int, int]
    microbatch: int
    attention: str
    fp8: bool
    optimizations: Optimizations
    tiles: tuple = ((64, 64), (128, 64), (64, 128), (128, 128))
