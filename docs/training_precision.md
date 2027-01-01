# 训练精度

| 实验 | BASE 参数 | 计算含义 |
| --- | --- | --- |
| 08-01 FP32 | `--compute-dtype=float32 --fp32-matmul-mode=strict` | FP32 参数、激活和严格矩阵运算 |
| 08-02 BF16 | `--compute-dtype=bfloat16` | BF16 计算；保留现有 Embedding 与优化器状态策略 |
| 08-03 FP8 | `--compute-dtype=bfloat16 --fp8` | BF16 基础计算，合格 Linear 使用 tensorwise E4M3/E5M2 FP8 GEMM |
| 08-04 FP32-TF32 | `--compute-dtype=float32 --fp32-matmul-mode=tf32` | FP32 参数和激活，允许 CUDA TF32 矩阵运算 |

BASE 使用 `python -m scripts.base_train`，SFT 使用 `python -m scripts.chat_sft`。SFT 当前只提供 FP32、BF16 和 FP32-TF32；FP8 训练路径只在 BASE 中实现。`auto` 在支持 BF16 的 CUDA 上选 BF16，其他设备选 FP32。显式 BF16 在不支持的设备上报错。`--strict-fp32` 是旧命令的严格模式别名，不能与 `--fp32-matmul-mode=tf32` 并用。`NANOCHAT_TRAIN_DTYPE` 和 `NANOCHAT_DTYPE` 只接受正式 dtype；FP16 会报错。

FP32 默认严格。TF32 模式会设置 PyTorch 的 `float32_matmul_precision=high`、CUDA matmul 和 cuDNN TF32 开关，并检查这些开关的实际值。PyTorch 的 `high` 允许使用 TF32，也可能选用其他快速矩阵算法；具体内核和加速比必须通过目标机器上的 profiler 与对照实验验证，不能仅凭模式名称认定。[PyTorch 精度说明](https://docs.pytorch.org/docs/main/generated/torch.set_float32_matmul_precision.html)。

FP8 仅支持 Tensorwise 动态缩放。启动时转换符合维度要求且拥有独立权重的 Linear。共享 LM Head 保留原始投影路径，Embedding 持有唯一参数。每种转换后的形状用真实权重和 16 行合成激活测试前向、输入梯度与权重梯度，两种精度共用同一上游梯度。相对于 BF16 的采样 RMS 相对误差上限为 0.20，余弦相似度下限为 0.98。零转换、非有限值或任一指标越界时停止训练。此预检覆盖启动时的算子数值，训练质量需要同数据的独立对照。

评估使用 BF16。训练报告和 checkpoint 的 `precision_report` 记录 compute dtype、FP32 矩阵模式、FP8 开关及 recipe、Embedding 策略、各组优化器状态策略、硬件 capability、实际 FP8 Linear 数量、评估 dtype 与版本。恢复训练核对这些字段，旧 checkpoint 沿用原有精度契约。

历史 FP16 checkpoint 可校验摘要并读取模型权重，评估时转换为当前 FP32/BF16 精度；不能直接恢复 FP16 训练。旧 FP16 权重读取和 FP8 内部数值路径保留必要的 FP16 数据类型处理。
