# Nanochat

Nanochat 是一个纯文本语言模型训练项目。用同一套 PyTorch 代码，可以从本地语料训练分词器和模型，做监督微调、评估、断点恢复和流式推理。

模型以自回归 Transformer 为基础，支持分组查询注意力（GQA）、旋转位置编码（RoPE）和稠密前馈层。可选架构包括混合专家（MoE）、稀疏注意力和循环注意力。不同架构支持的精度和执行后端见[训练精度](docs/training_precision.md)与[注意力执行](docs/attention_execution.md)。

## 快速开始

在 Linux 或 WSL 中安装 uv，使用 Python 3.10–3.12。下面的 CPU 示例使用合成语料，无需下载模型或数据集。

```bash
git clone https://github.com/2434512834/nanochat.git
cd nanochat
uv sync --locked --extra cpu
source .venv/bin/activate
python -m nanochat --help
python -m nanochat smoke --device-type cpu --mode smoke
```

示例在临时目录依次运行分词器、预训练（BASE）、监督微调（SFT）、恢复和生成。最后一行 JSON 的 `status` 应为 `passed`。其中包含故意中断的子进程，用于检查恢复能力。若要保留训练结果，请按下文的本地语料流程运行。

## 安装

项目默认使用 Python 3.10。在仓库根目录按设备选择一个环境。

| 环境 | 安装命令 |
| --- | --- |
| CPU | `uv sync --locked --extra cpu` |
| NVIDIA GPU（CUDA 12.8） | `uv sync --locked --extra gpu` |
| NVIDIA GPU（CUDA 12.8）和 FlashAttention 2 | `uv sync --locked --extra gpu --extra fa2` |

安装后运行 `source .venv/bin/activate`，下文的 `python` 命令使用这个环境。改用 `uv run` 时，保留同步时的 `--extra cpu` 或 `--extra gpu`。不带 extra 时，PyTorch 来自默认包索引，在 WSL 上会安装带 CUDA 依赖的版本。CPU 和 GPU extra 互斥。FlashAttention 2 面向 Linux x86_64，源码构建需要可用的 CUDA Toolkit 和 `nvcc`，非标准安装路径可通过 `CUDA_HOME` 指定。

需要流式 JSON 或 Excel 数据处理时，给安装命令加上 `--extra data`。运行测试时显式启用开发依赖，完整命令见下文的测试部分。
Hugging Face 格式导入和导出使用 `--extra hf`，基准评估使用 `--extra eval` 安装 [EleutherAI LM Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness/releases/tag/v0.4.13) 及 Hugging Face 后端。研究 Notebook 使用 `--group research`。

## 训练

CUDA 训练共用一个启动器，按显卡选择入口。用 `bash runs/consumer.sh check` 核对消费级显卡，A100 或 A800 则替换为对应入口。[训练入口与迁移指南](docs/training_launchers.md)

| 显卡 | 入口 |
| --- | --- |
| A100 系列 | `runs/a100.sh` |
| A800 系列 | `runs/a800.sh` |
| RTX 3090、4090、4060、4060 Ti、5090 等 | `runs/consumer.sh` |

CPU 使用 `python -m nanochat train cpu base --threads 4 -- TRAINER_FLAGS`，H100 使用 `python -m nanochat train gpu h100 base -- TRAINER_FLAGS`。其他 CUDA 卡可用 `python -m nanochat train gpu auto`。将 `base` 换为 `sft` 可启动监督微调。

直接运行训练器可用 `python -m scripts.base_train` 和 `python -m scripts.chat_sft`。注意力后端由训练选项和 GPU profile 确定。安装 `fa2` extra 后，使用 `--attention-backend=fa2` 选择 FlashAttention 2。RTX 4060 的 BF16 循环注意力整序列优化使用仓库内的 PyTorch 实现，外部 FLA 后端可用于对照实验。

BASE 和 SFT 接受 `--training-config`。参考 [BASE JSON 样例](configs/training/base.example.json)。优先级从低到高依次为训练器默认值、`--data-profile`、训练 JSON、显式命令行选项。CUDA 启动器根据显存和计算能力填补未指定的 microbatch 与精度。`--dry-run` 输出解析后的选项，正式训练将有效配置写入 checkpoint 元数据。

### 准备本地语料和分词器

下面使用仓库的 LCCC 配置。将 `raw` 指向包含 `LCCC-base-split/` 的目录，文件名以 [语料配置](configs/data/datasets.example.yaml) 为准。安装时选择 `--extra data`。转换会将每个数据集写入以其名称命名的子目录，`--preserve-turns` 为 SFT 保留原始对话轮次。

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
python -m data.cli verify --dataset-dir "$dataset" --reject-cross-split \
  --identity-not-applicable source_document_id
python -m scripts.tok_train --dataset-path "$dataset"
```

### 预训练、监督微调和推理

分词器只采样 Train。使用 Val 进行训练期间评估和模型选择，把 Test 留给冻结模型后的评估。首次检查入口时，可以用仓库自带的合成语料执行 `python -m scripts.verify_text_training --device-type=cpu --mode=all`。下列示例使用消费级 CUDA 入口，A100 或 A800 可替换 `launcher`。模型配置和训练预算按显存和语料调整。

```bash
launcher=runs/consumer.sh
bash "$launcher" base -- --dataset-path "$dataset" --model-tag=zh-base \
  --depth=6 --max-seq-len=512 --eval-final-only --core-metric-every=-1
base_step=$(python -m scripts.training_result checkpoint "$NANOCHAT_BASE_DIR" zh-base base)
bash "$launcher" sft -- --init-model-tag=zh-base --model-step="$base_step" \
  --model-tag=zh-sft --sft-dataset-path="$dataset" --chatcore-every=-1
sft_step=$(python -m scripts.training_result checkpoint "$NANOCHAT_BASE_DIR" zh-sft sft)
python -m nanochat infer --source=sft --model-tag=zh-sft --step="$sft_step" \
  --prompt '请用中文解释为什么天空是蓝色的。'
```

训练中断后，在同一 `NANOCHAT_BASE_DIR` 中以原模型标签和 `--resume` 重新运行对应阶段。上面的 checkpoint 查询只返回已经正式发布的步数。

九阶段正式训练使用 [formal_stages.py](scripts/formal_stages.py) 和 [配置模板](configs/training/nine_stage_formal.example.json)。运行前填写冻结语料、Tokenizer、教师模型和评估资产。

专项训练见 [九阶段训练](docs/nine_stage_training.md)、[训练计算预算](docs/training_compute.md)与[精度实验](docs/precision_experiments.md)。

## 本地对话服务

在 WSL 中激活项目虚拟环境，使用训练时的 `NANOCHAT_BASE_DIR`，并选择已发布的 SFT 模型标签。

```bash
python -m scripts.chat_serve @configs/inference/chat_serve.args --model-tag=zh-sft
```

打开 [本地 Nanochat](http://localhost:8080) 进行流式多轮对话。OpenAI Python SDK 或支持自定义 API 地址的客户端使用以下配置。

| 配置 | 值 |
| --- | --- |
| Base URL | `http://127.0.0.1:8080/v1` |
| 模型 | `nanochat` |
| API Key | `local`（客户端占位值） |

在已安装 OpenAI Python SDK 的客户端环境中，可以这样发起对话。

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
reply = client.chat.completions.create(
    model="nanochat",
    messages=[{"role": "user", "content": "你好"}],
    max_completion_tokens=64,
)
print(reply.choices[0].message.content)
```

服务绑定到回环地址，提供 `GET /health`、`GET /v1/models`、`POST /v1/chat/completions` 和 `POST /v1/completions`。聊天使用文本消息和 `max_completion_tokens`，续写使用文本提示和 `max_tokens`。两个生成端点均支持 `stream: true`、`temperature`、`top_p`、`seed`、`frequency_penalty` 和 `presence_penalty`。

## 评估与基准

使用冻结 checkpoint 和独立 Test 切分测量 BASE 的 bits-per-byte。

```bash
python -m nanochat eval-base --model-tag zh-base --step "$base_step" \
  --eval bpb --split test --dataset-path "$dataset" --device-batch-size 1
```

对话评估用 `python -m nanochat eval-chat --help`，推理吞吐和延迟基准用 `python -m nanochat benchmark --help`，验证计划用 `python -m nanochat validate --help`。历史性能数据按设备、后端和配方记录。 [GPU 精度验证](docs/gpu_precision.md)

## 仓库结构

| 目录 | 内容 |
| --- | --- |
| `nanochat/` | 模型、训练组件、Checkpoint、生成和量化运行时 |
| `scripts/`、`data/`、`eval/` | CLI、语料准备和评估 |
| `configs/`、`runs/` | 配方、硬件资源预检和三个 GPU 启动器 |
| `advanced_llm/`、`experiments/`、`research/` | 专项架构、研究实验和复现证据 |
| `tasks/`、`rsi/` | 对话任务与算术自训练实验 |
| `dev/`、`patches/` | 开发工具、参考 Notebook 和可选的第三方补丁 |
| `tests/`、`docs/` | 回归测试和使用文档 |

## 测试与文档

```bash
uv sync --locked --extra cpu --extra hf --extra eval --group dev
source .venv/bin/activate
python -m pytest -q tests/test_training_entrypoints.py tests/test_checkpoint_execution.py
python -m pytest -q
```

- 开始训练前可查阅[数据隔离](docs/data_isolation.md)、[CPU 训练](docs/cpu_training.md)和[GPU 精度矩阵](docs/gpu_precision.md)。
- 修改训练代码前可查阅[运行模式](docs/training_engines.md)、[检查点与恢复](docs/text_training_checkpoint.md)和[训练验收](docs/text_training_verification.md)。
- 更多检查命令见[贡献指南](CONTRIBUTING.md)，本地验证范围见[发布验收](docs/release-audit.md)。

## 限制与引用

合成语料验收覆盖训练和恢复正确性。模型质量需要在独立数据上评估。FP8、FlashAttention 和可选 Triton 后端依赖具体 GPU 架构与软件版本。发布的模型与语料应随各自的版本、来源、校验和与许可一起分发。

本仓库源自 Andrej Karpathy 的 Nanochat。感谢 Keller Jordan 的 Muon 实现和 Flash Linear Attention 项目。引用时注明上游项目及本仓库使用的 commit。 [引用信息](CITATION.cff) · [MIT 许可](LICENSE) · [第三方来源](docs/third-party.md) · [更新记录](CHANGELOG.md)
