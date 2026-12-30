from .schema import Optimizations, Profile

PROFILE = Profile("5090", "Blackwell", "experiment", (12, 0), 8, "sdpa", True,
                  optimizations=Optimizations(
                      grouped_gemm=True, moe_fusion=True, fused_ce=True,
                      cuda_graph=True, compile_projection=False,
                      compile_rmsnorm=False, tune_gemm=True,
                  ))
