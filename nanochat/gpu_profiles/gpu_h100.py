from .schema import Optimizations, Profile

PROFILE = Profile("h100", "Hopper", "production", (9, 0), 16, "fa3", True,
                  optimizations=Optimizations(
                      grouped_gemm=True, moe_fusion=True, fused_ce=True,
                      cuda_graph=True, compile_projection=False,
                      compile_rmsnorm=False, tune_gemm=True,
                  ))
