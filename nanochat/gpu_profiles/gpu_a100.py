from .schema import Optimizations, Profile

PROFILE = Profile("a100", "Ampere", "production", (8, 0), 16, "fa2", False,
                  optimizations=Optimizations(
                      grouped_gemm=True, moe_fusion=True, fused_ce=True,
                      cuda_graph=True, compile_projection=True,
                      compile_rmsnorm=True, tune_gemm=True,
                  ))
