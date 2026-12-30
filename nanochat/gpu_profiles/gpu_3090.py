from .schema import Optimizations, Profile

PROFILE = Profile("3090", "Ampere", "experiment", (8, 6), 4, "fa2", False,
                  optimizations=Optimizations(
                      grouped_gemm=True, moe_fusion=True, fused_ce=True,
                      cuda_graph=True, compile_projection=False,
                      compile_rmsnorm=False, tune_gemm=True,
                  ))
