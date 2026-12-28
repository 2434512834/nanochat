# Nanochat

训练精度实验分为 FP32、BF16、FP8 和 FP32-TF32 四项。FP8 使用 BF16 激活与 Tensorwise FP8 矩阵乘法；FP32-TF32 保留 FP32 参数和激活，仅允许 CUDA 的 TF32 矩阵计算。新训练不接受 FP16。

精度参数、硬件限制和 checkpoint 规则见 [训练精度说明](docs/training_precision.md)。四组对照实验的命令和结果格式见 [精度实验](docs/precision_experiments.md)，GPU 能力与验证状态见 [GPU 精度矩阵](docs/gpu_precision.md)，测试状态见 [精度测试](docs/testing_precision.md)。
