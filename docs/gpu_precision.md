# GPU 精度兼容矩阵

| GPU | Compute capability | BF16 / TF32 硬件条件 | 本项目 FP8 门槛 | 实际训练验证 |
| --- | --- | --- | --- | --- |
| RTX 4060 | 8.9 | 满足 | 满足 SM 门槛，仍须通过 PyTorch `scaled_mm` 预检 | NOT RUN |
| RTX 4090 | 8.9 | 满足 | 满足 SM 门槛，仍须通过预检 | NOT RUN |
| RTX 5090 | 12.0 | 满足 | 满足 SM 门槛，需兼容的 PyTorch/CUDA 构建并通过预检 | NOT RUN |
| RTX 3090 | 8.6 | 满足 | 不满足本项目 SM 8.9 门槛 | NOT RUN |
| A100 | 8.0 | 满足 | 不满足本项目 SM 8.9 门槛 | NOT RUN |
| H100 | 9.0 | 满足 | 满足 SM 门槛，仍须通过预检 | NOT RUN |

这里的“满足”只表示硬件架构门槛。PyTorch 算子能力由安装版本决定；项目实现能力由 `nanochat/fp8.py` 的门槛、维度检查及 `preflight_float8_training` 决定；实际通过必须在对应机器运行。RTX 4060 尤其需要测量真实 FP8 GEMM 的前向误差、反向误差和加速比。

硬件 capability 参考 [NVIDIA CUDA GPU 列表](https://developer.nvidia.com/cuda/gpus)及[NVIDIA 开发者论坛的 4060/5090 说明](https://forums.developer.nvidia.com/t/newbie-5090-passing-cuda-launch-blocking-1-problem/326380)；PyTorch `scaled_mm` 的设备与对齐约束参考[实现源码](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cuda/ScaledBlas.cpp)。
