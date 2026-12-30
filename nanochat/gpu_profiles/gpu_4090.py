from .schema import Optimizations, Profile

PROFILE = Profile("4090", "Ada", "experiment", (8, 9), 8, "fa2", True,
                  optimizations=Optimizations(
                      grouped_gemm=True, moe_fusion=True, fused_ce=True,
                      cuda_graph=True, compile_projection=False,
                      compile_rmsnorm=False, tune_gemm=True,
                  ))
