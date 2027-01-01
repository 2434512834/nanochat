# Nanochat

Nanochat 是面向纯文本语言模型的 PyTorch 项目，覆盖分词、预训练、监督微调、评估、checkpoint 恢复和流式推理。模型包含 Dense Transformer、GQA 和可选的 MoE、稀疏及循环注意力路径。请在 Linux 中运行，Windows 用户使用 WSL。运行 `python -m nanochat --help` 查看入口。

## 安装

在 Linux 中使用 Python 3.10–3.12 和 uv。仓库默认选择 Python 3.10。在仓库根目录按用途选择一条命令。

| 环境 | 安装命令 |
| --- | --- |
| CPU | `uv sync --locked --extra cpu` |
| NVIDIA GPU（CUDA 12.8） | `uv sync --locked --extra gpu` |
| NVIDIA GPU（CUDA 12.8）和 FlashAttention 2 | `uv sync --locked --extra gpu --extra fa2` |

安装后运行 `source .venv/bin/activate`，下文的 `python` 命令使用这个环境。改用 `uv run` 时，保留同步时的 `--extra cpu` 或 `--extra gpu`。不带 extra 时，PyTorch 来自默认包索引，在 WSL 上会安装带 CUDA 依赖的版本。CPU 和 GPU extra 互斥。FlashAttention 2 面向 Linux x86_64，源码构建需要可用的 CUDA Toolkit 和 `nvcc`，非标准安装路径可通过 `CUDA_HOME` 指定。

需要流式 JSON 或 Excel 数据处理时，给安装命令加上 `--extra data`。运行测试时显式启用开发依赖，例如 `uv run --locked --extra cpu --group dev pytest`。
Hugging Face 格式导入和导出使用 `--extra hf`，研究 Notebook 使用 `--group research`。

## 最小训练和推理

从干净检出开始，以下命令通过自带的合成语料运行 Tokenizer、BASE、SFT、checkpoint 恢复和文本生成。

```bash
git clone https://github.com/2434512834/nanochat.git
cd nanochat
uv sync --locked --extra cpu
source .venv/bin/activate
python -m nanochat smoke --device-type cpu --mode smoke
```

命令使用临时目录，完成后输出验证结果 JSON。`--mode all` 额外运行微型语料过拟合检查。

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

### 从本地语料训练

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
python -m scripts.tok_train --dataset-path "$dataset" --jieba
```

Tokenizer 只采样 Train。使用 Val 进行训练期间评估和模型选择，把 Test 留给冻结模型后的评估。首次检查入口时，可以用仓库自带的合成语料执行 `python -m scripts.verify_text_training --device-type=cpu --mode=all`。下列示例使用消费级 CUDA 入口，A100 或 A800 可替换 `launcher`。模型配置和训练预算按显存和语料调整。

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

MiniMind 64M 对照训练使用 `python -m scripts.minimind_train all RAW WORK zero` 或 `full`。对照分词需要 `tokenizers`，官方模型评估需要 `transformers>=4.57,<5` 和 `lm-eval[hf]`。

训练精度实验分为 FP32、BF16、FP8 和 FP32-TF32 四项。FP8 使用 BF16 激活与 Tensorwise FP8 矩阵乘法；FP32-TF32 保留 FP32 参数和激活，仅允许 CUDA 的 TF32 矩阵计算。新训练不接受 FP16。

精度参数、硬件限制和 checkpoint 规则见 [训练精度说明](docs/training_precision.md)。四组对照实验的命令和结果格式见 [精度实验](docs/precision_experiments.md)，GPU 能力与验证状态见 [GPU 精度矩阵](docs/gpu_precision.md)，测试状态见 [精度测试](docs/testing_precision.md)。

BASE 的 FLOPs 预算、动态长度与架构覆盖范围见 [训练计算预算](docs/training_compute.md)。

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
| `tests/`、`docs/` | 回归测试和使用文档 |

## 限制与引用

合成语料验收覆盖训练和恢复正确性。模型质量需要在独立数据上评估。FP8、FlashAttention 和可选 Triton 后端依赖具体 GPU 架构与软件版本。发布的模型与语料应随各自的版本、来源、校验和与许可一起分发。

本仓库源自 Andrej Karpathy 的 Nanochat。引用时注明上游项目及本仓库使用的 commit。 [引用信息](CITATION.cff) · [MIT 许可](LICENSE) · [第三方来源](docs/third-party.md) · [贡献指南](CONTRIBUTING.md) · [发布验收](docs/release-audit.md)
