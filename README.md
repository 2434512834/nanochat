# Nanochat

Nanochat 提供纯文本 Transformer 的分词、预训练、评估、checkpoint 恢复和流式生成。训练入口为 `python -m scripts.base_train`，文本推理入口为 `python -m scripts.chat_cli`。在 WSL 的 Linux 环境运行这些命令。

## 安装

在 WSL 的 Linux 中使用 Python 3.10 或更新版本和 uv。在仓库根目录按用途选择一条命令。

| 环境 | 安装命令 |
| --- | --- |
| CPU | `uv sync --locked --extra cpu` |
| NVIDIA GPU（CUDA 12.8） | `uv sync --locked --extra gpu` |
| NVIDIA GPU（CUDA 12.8）和 FlashAttention 2 | `uv sync --locked --extra gpu --extra fa2` |

不带 extra 时，PyTorch 来自默认包索引。在 WSL 上要安装 CPU wheel，请显式选择 `cpu`。CPU 和 GPU extra 互斥。FlashAttention 2 面向 Linux x86_64，源码构建需要本机 CUDA 工具链，包括 `nvcc`。

需要流式 JSON 或 Excel 数据处理时，给安装命令加上 `--extra data`。运行测试时显式启用开发依赖，例如 `uv run --locked --extra cpu --group dev pytest`。

## 训练

默认注意力使用 PyTorch SDPA，RTX 4060 的 BF16 循环注意力整序列优化使用仓库内的 PyTorch 实现。外部 FlashAttention 和 FLA 后端可显式用于对照实验。A100/A800 启动脚本可用 `NANOCHAT_TRAIN_ATTENTION_BACKEND=fa2` 复现原 FA2 路径。RTX 4060 使用外部 FA2 时，先安装 `fa2` extra，再在运行配置中选择该后端。

从原始数据训练纯文本模型，请按[纯文本训练流程](docs/text_training.md)运行 Tokenizer、Base、SFT 和 Chat CLI。生产 checkpoint 的发布与恢复规则见[训练状态说明](docs/text_training_checkpoint.md)。小模型可用 `python -m scripts.verify_text_training --device-type=cpu --mode=all` 执行独立验收。

九阶段正式训练、分段准入和历史 D32 / MID 入口见[九阶段正式训练入口](docs/nine_stage_training.md)。

MiniMind 小包和全量语料的 64M 对照实验见[训练与验收步骤](docs/minimind_comparison.md)。

训练精度实验分为 FP32、BF16、FP8 和 FP32-TF32 四项。FP8 使用 BF16 激活与 Tensorwise FP8 矩阵乘法；FP32-TF32 保留 FP32 参数和激活，仅允许 CUDA 的 TF32 矩阵计算。新训练不接受 FP16。

精度参数、硬件限制和 checkpoint 规则见 [训练精度说明](docs/training_precision.md)。四组对照实验的命令和结果格式见 [精度实验](docs/precision_experiments.md)，GPU 能力与验证状态见 [GPU 精度矩阵](docs/gpu_precision.md)，测试状态见 [精度测试](docs/testing_precision.md)。
