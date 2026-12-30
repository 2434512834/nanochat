# Nanochat

Nanochat 提供纯文本 Transformer 的分词、预训练、评估、checkpoint 恢复和流式生成。训练入口为 `python -m scripts.base_train`，文本推理入口为 `python -m scripts.chat_cli`。在 WSL 的 Linux 环境运行这些命令。

文本推理直接使用原始问题（以及正常会话历史）生成回答，不再开启 ISN 的理解文本生成和二次输入阶段。旧 checkpoint 使用的 tokenizer 特殊 token 和历史训练数据仍可保留。

从原始数据训练纯文本模型，请按[纯文本训练流程](docs/text_training.md)运行 Tokenizer、Base、SFT 和 Chat CLI。生产 checkpoint 的发布与恢复规则见[训练状态说明](docs/text_training_checkpoint.md)。小模型可用 `python -m scripts.verify_text_training --device-type=cpu --mode=all` 执行独立验收。

九阶段正式训练、分段准入和历史 D32 / MID 入口见[九阶段正式训练入口](docs/nine_stage_training.md)。

训练精度实验分为 FP32、BF16、FP8 和 FP32-TF32 四项。FP8 使用 BF16 激活与 Tensorwise FP8 矩阵乘法；FP32-TF32 保留 FP32 参数和激活，仅允许 CUDA 的 TF32 矩阵计算。新训练不接受 FP16。

精度参数、硬件限制和 checkpoint 规则见 [训练精度说明](docs/training_precision.md)。四组对照实验的命令和结果格式见 [精度实验](docs/precision_experiments.md)，GPU 能力与验证状态见 [GPU 精度矩阵](docs/gpu_precision.md)，测试状态见 [精度测试](docs/testing_precision.md)。
