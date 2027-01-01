# 纯文本训练流程

在 WSL 的 Linux 中进入仓库根目录。GPU 训练使用支持 WSL CUDA 的 NVIDIA 驱动。安装依赖时选择 CPU 或 GPU 环境。

```bash
uv sync --extra data --extra gpu
# CPU 环境使用 uv sync --extra data --extra cpu
source .venv/bin/activate
export NANOCHAT_BASE_DIR="$PWD/outputs/my-text-run"
export WANDB_MODE=disabled
```

RTX 4060 和 4060 Ti 上的新 BASE 与 SFT 省略 Attention 后端时默认使用 SDPA，CUDA BF16 训练计算走 Math。可显式指定 `--attention-backend=auto` 请求自动解析，也可指定 `fa2` 或 `fa3`。恢复时省略后端或指定 `auto` 会沿用已记录的后端。需要外部 FA2 时，可在 GPU 环境追加 `--extra fa2` 并指定 `--attention-backend=fa2`。

## 数据准备

为每个用途保留独立的 `train/`、`val/`、`test/`。Base Parquet 至少提供非空 UTF-8 字符串列 `text`，每行一个文档。建议保留 `document_id` 和来源字段，便于追踪同一原始文档的派生内容。LCCC SFT 使用 `turns` 列保存按顺序排列的对话轮次。一个原始会话及其派生样本应归在同一 split。训练、选型和提前停止只使用 Train、Val。Test 留给冻结模型后的评估。

本地中文 LCCC 数据可以使用以下转换入口。配置文件中的路径和分片名应指向你的原始语料。若 Base 和 SFT 共用语料，保留同一来源的划分并核对跨阶段留出集的来源记录。

```bash
export NANOCHAT_DATASET_DIR="$PWD/data-local/lccc-converted"
python -m data.cli convert --config configs/data/datasets.example.yaml \
  --output-dir "$NANOCHAT_DATASET_DIR"
python -m data.cli verify --dataset-dir "$NANOCHAT_DATASET_DIR" --reject-cross-split \
  --identity-not-applicable source_document_id
python -m scripts.tok_train --dataset-path "$NANOCHAT_DATASET_DIR" --jieba
```

Tokenizer 默认词表目标为 32,768，仅从 Train 抽样。训练清单记录输入 shard、抽样参数和实际词表。小语料可得到更小的词表，Base 将使用快照中的实际词表大小。

## Base 预训练

```bash
python -m scripts.base_train \
  --dataset-path "$NANOCHAT_DATASET_DIR" --model-tag=zh-base \
  --attention-backend=auto --eval-final-only

base_step=$(python -m scripts.training_result checkpoint "$NANOCHAT_BASE_DIR" zh-base base)
python -m eval.base_eval --source=base --model-tag=zh-base --step="$base_step" \
  --eval=bpb --split=val --dataset-path "$NANOCHAT_DATASET_DIR"
```

该命令保留最终 CORE 和生成预览。离线训练且未准备 CORE 资源时，在首次启动时加 `--core-metric-every=-1`。最终 BPB 验证仍须运行。恢复沿用原先的评测计划。如果缺少 CORE 资源，补全资源后执行恢复。

默认 Base 为 20 层、宽度 1280、10 个查询头、2 个 KV 头、2048 上下文，训练预算取 12 倍缩放参数量并向下取整到完整更新。批量默认是一个全局 microbatch。单卡配置可约束每卡 microbatch，可用 `--total-batch-size` 指定全局 Token 数。该值须为各 rank 的 microbatch Token 数之和的整数倍。改变深度时须验证查询头数能被 KV 头数整除。短预算使用 `--num-iterations`，固定计算预算使用 `--target-flops`。实际预算与参数、学习率、权重衰减、精度及 Attention 后端在启动日志和 checkpoint 中记录。

```bash
# 从该任务的最新可恢复边界继续，或完成剩余终点评测
python -m scripts.base_train --resume --model-tag=zh-base
# 已知确切边界时，也可指定 --resume-from-step=<step>
```

## SFT

本地对话集与默认混合配方任选其一，使用独立输出标签。默认混合训练使用 SmolTalk、MMLU auxiliary_train 与 GSM8K train，配置的保留集参与隔离审计。默认 Base optimizer 策略需要可用且 rank 兼容的状态。只继承权重时指定 `--load-optimizer=0`。

```bash
python -m scripts.chat_sft \
  --init-model-tag=zh-base --model-step="$base_step" --model-tag=zh-sft \
  --sft-dataset-path "$NANOCHAT_DATASET_DIR" --save-every-seconds=900

python -m scripts.chat_sft \
  --init-model-tag=zh-base --model-step="$base_step" --model-tag=mixed-sft \
  --save-every-seconds=900
```

正式验证默认要求 128 个不同样本、4,096 个监督目标和每个验证任务至少 8 个样本。BPB、Assistant End 准确率、统计计数和资格结果位于 checkpoint 目录中的终点评测报告。明确需要对本地 Test 进行一次评估时，可配置 `--sft-test-tokens`。独立的合成数据验收使用验收程序内的最小门槛。

```bash
python -m scripts.chat_sft --resume --model-tag=zh-sft
# 已知确切边界时，也可指定 --resume-step=<step>
sft_step=$(python -m scripts.training_result checkpoint "$NANOCHAT_BASE_DIR" zh-sft sft)
python -m scripts.chat_cli --source=sft --model-tag=zh-sft --step="$sft_step" \
  --prompt '请用中文解释为什么天空是蓝色的。'
```

管道自动化应检查每次训练与 checkpoint 查询的退出码。终点验证失败或 SFT 验证不合格时，按 [checkpoint 状态与恢复](text_training_checkpoint.md)定位结果。
