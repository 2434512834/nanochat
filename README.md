# Nanochat

Nanochat 提供纯文本 Transformer 的分词、预训练、评估、checkpoint 恢复和流式生成。训练入口为 `python -m scripts.base_train`，文本推理入口为 `python -m scripts.chat_cli`。在 WSL 的 Linux 环境运行这些命令。

## 安装

在 WSL 的 Linux 中使用 Python 3.10–3.12 和 uv。仓库默认选择 Python 3.10。在仓库根目录按用途选择一条命令。

| 环境 | 安装命令 |
| --- | --- |
| CPU | `uv sync --locked --extra cpu` |
| NVIDIA GPU（CUDA 12.8） | `uv sync --locked --extra gpu` |
| NVIDIA GPU（CUDA 12.8）和 FlashAttention 2 | `uv sync --locked --extra gpu --extra fa2` |

安装后运行 `source .venv/bin/activate`，下文的 `python` 命令使用这个环境。改用 `uv run` 时，保留同步时的 `--extra cpu` 或 `--extra gpu`。不带 extra 时，PyTorch 来自默认包索引，在 WSL 上会安装带 CUDA 依赖的版本。CPU 和 GPU extra 互斥。FlashAttention 2 面向 Linux x86_64，源码构建需要可用的 CUDA Toolkit 和 `nvcc`，非标准安装路径可通过 `CUDA_HOME` 指定。

需要流式 JSON 或 Excel 数据处理时，给安装命令加上 `--extra data`。运行测试时显式启用开发依赖，例如 `uv run --locked --extra cpu --group dev pytest`。

## 训练

默认注意力使用 PyTorch SDPA，RTX 4060 的 BF16 循环注意力整序列优化使用仓库内的 PyTorch 实现。外部 FlashAttention 和 FLA 后端可显式用于对照实验。A100/A800 启动脚本可用 `NANOCHAT_TRAIN_ATTENTION_BACKEND=fa2` 复现原 FA2 路径。RTX 4060 使用外部 FA2 时，先安装 `fa2` extra，再在运行配置中选择该后端。

### 从本地语料训练

下面使用仓库的 LCCC 配置。将 `raw` 指向包含 `LCCC-base-split/` 的目录，文件名以 [语料配置](data/parquet/datasets.example.yaml) 为准。安装时选择 `--extra data`。转换会将每个数据集写入以其名称命名的子目录，`--preserve-turns` 为 SFT 保留原始对话轮次。

```bash
set -e
raw=/path/to/raw-corpora
converted="$PWD/data-local/lccc-converted"
export NANOCHAT_BASE_DIR="$PWD/outputs/my-text-run"
export WANDB_MODE=disabled

python -m data.cli validate --dataset-path "$raw"
python -m data.cli convert --dataset-path "$raw" --output-dir "$converted" \
  --preserve-turns --session-isolation
dataset="$converted/lccc_base"
python -m data.cli verify --dataset-dir "$dataset" --reject-cross-split
python -m scripts.tok_train --dataset-path "$dataset" --jieba
```

Tokenizer 只采样 Train。使用 Val 进行训练期间评估和模型选择，把 Test 留给冻结模型后的评估。首次检查入口时，可以用仓库自带的合成语料执行 `python -m scripts.verify_text_training --device-type=cpu --mode=all`。下列命令使用实际语料和训练器默认预算，模型配置和显存需求按硬件调整。

```bash
python -m scripts.base_train --dataset-path "$dataset" --model-tag=zh-base \
  --eval-final-only --core-metric-every=-1
base_step=$(python -m scripts.training_result checkpoint "$NANOCHAT_BASE_DIR" zh-base base)
python -m scripts.chat_sft --init-model-tag=zh-base --model-step="$base_step" \
  --model-tag=zh-sft --sft-dataset-path="$dataset" --chatcore-every=-1
sft_step=$(python -m scripts.training_result checkpoint "$NANOCHAT_BASE_DIR" zh-sft sft)
python -m scripts.chat_cli --source=sft --model-tag=zh-sft --step="$sft_step" \
  --prompt '请用中文解释为什么天空是蓝色的。'
```

训练中断后，在同一 `NANOCHAT_BASE_DIR` 中以原模型标签和 `--resume` 重新运行对应阶段。上面的 checkpoint 查询只返回已经正式发布的步数。

九阶段正式训练使用 [formal_stages.py](scripts/formal_stages.py) 和 [配置模板](runs/nine_stage_formal.example.json)。运行前填写冻结语料、Tokenizer、教师模型和评估资产。

MiniMind 小包及全量语料的 64M 对照训练使用 [minimind_stages.sh](runs/minimind_stages.sh)，参数为原始语料目录、运行目录和 `zero` 或 `full`。对照分词需要 `tokenizers`，官方模型评估需要 `transformers>=4.57,<5` 和 `lm-eval[hf]`。使用 `--evaluate` 前，将这些包安装到 `MINIMIND_PYTHON` 指向的环境。

训练精度实验分为 FP32、BF16、FP8 和 FP32-TF32 四项。FP8 使用 BF16 激活与 Tensorwise FP8 矩阵乘法；FP32-TF32 保留 FP32 参数和激活，仅允许 CUDA 的 TF32 矩阵计算。新训练不接受 FP16。

精度参数、硬件限制和 checkpoint 规则见 [训练精度说明](docs/training_precision.md)。四组对照实验的命令和结果格式见 [精度实验](docs/precision_experiments.md)，GPU 能力与验证状态见 [GPU 精度矩阵](docs/gpu_precision.md)，测试状态见 [精度测试](docs/testing_precision.md)。
