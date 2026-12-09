# nanochat 核心工作树

本仓库只保留可执行的模型业务链路、运行环境声明和必要配置。数据集、模型权重、训练输出、评测报告、缓存和临时文件统一放在 `D:\data\chat`（WSL 为 `/mnt/d/data/chat`），不写回源码目录。

## 环境

虚拟环境和构建缓存均放在源码目录之外：

```bash
export UV_PROJECT_ENVIRONMENT=/mnt/d/Python/chat/.venv
export UV_CACHE_DIR=/mnt/d/data/chat/uv-cache
export CARGO_TARGET_DIR=/mnt/d/data/chat/cargo-target

uv sync --extra cpu   # CPU
uv sync --extra gpu   # CUDA 12.8
export NANOCHAT_BASE_DIR=/mnt/d/data/chat
```

当前工作树不包含云端 bootstrap/deploy 脚本，因此不要按旧文档调用
`deploy/*.sh`。云服务器同样应把虚拟环境、数据、checkpoint、日志和缓存放在源码
目录之外，并使用锁定的 `uv.lock` 创建环境。

数学 verifier 只使用无额外依赖的确定性数字、分数和精确文本判定。
`symbolic_backend` 只接受 `"off"`；任何符号解析配置都会失败关闭，因为不再允许
SymPy 解析不可信的模型输出。项目也不再提供 `verifiers` extra。

## 核心流程

脚本按用途放在三个子目录。推荐通过 `python -m` 调用新路径。

- `scripts/data_download/` 下载 Hugging Face 数据集、准备任务 Parquet 缓存。
- `scripts/data_cleaning/` 清洗本地预训练语料并转换成 Parquet。
- `scripts/evaluation/` 运行模型和分词器评测、质量门、数据审计及运行时基准测试。

原有 `python -m scripts.<模块名>` 命令仍可使用。

### 1. 文本清洗与 Parquet

数据相关脚本按职责组织：

- `data/acquisition/`：原始 Hugging Face 文件下载。
- `data/tasks/`：任务和评测数据集准备。
- `data/base/`：预训练 JSONL 清洗、Parquet 转换和发布。
- `data/sft/`：数学、可验证任务和蒸馏数据准备。
- `data/rl/`：多领域 RLVR 任务的 Parquet 转换。

本地 SFT 和多领域 RLVR 可以将每个数据划分单独转换为 Parquet：

```bash
python -m data.sft.prepare_sft_parquet --input sft-train.jsonl --output sft-train.parquet
python -m data.rl.prepare_rl_parquet --input rl-train.jsonl --output rl-train.parquet
```

SFT 的 Parquet 保留有序对话、推理内容和 SFT 选项，可用 `--local-sft-train`、`--local-sft-val` 读取。
转换后的对话用默认的 `auto` 或 `messages` 格式读取。RLVR 的 Parquet 保留提示词、判分规则和过程检查，
可用 `--task-train`、`--task-val` 读取。验证集可用相同命令单独转换。

`data.base.prepare_pretrain_data` 接受 UTF-8 TXT、CSV、JSON、JSONL、JSONL.GZ 和 Parquet。结构化输入用 `--text-field` 指定文本列或嵌套字段，默认是 `text`。CSV 需要表头。JSON 数组逐条读取，`data`、`train`、`examples`、`rows` 容器中的数组会暂存到临时文件，以处理容器字段之后的其他顶层字段。

TXT 默认保持一文件一文档。整文件读取限制默认为 64 MiB，必须保持更大单篇文档的边界时可显式设置 `--txt-document-max-bytes`。大文件可选 `--txt-mode line` 按行、`--txt-mode paragraph` 按空行或 `--txt-mode chunk --txt-chunk-chars 65536` 按字符数分块。普通转换保留原始文本和重复记录，按显式输入写入训练集和验证集的 Parquet 分片，发布前校验输出。

BASE 和对话数据准备必须分别指定 `--train-input` 与 `--val-input`。BASE Catalog 模式读取记录中已声明的 split。
从原始语料启动分词器或 BASE 训练时，请加 `--clean-text` 生成门禁要求的清洗证明。

BASE 对话、SFT 和 RLVR 转换也使用共享读取层。CSV 中本应为对象或数组的字段用 JSON 表示，例如 `messages` 或 `verifier`。训练继续读取各阶段的标准产物。HF 仓库文件按已有哈希校验机制续传，工作簿采集器的直连 HTTP 下载凭强 ETag 和 Range 续传。

顺序格式读取时同步计算源文件 SHA256。Parquet 通过固定的文件句柄顺序计算哈希，再分批解码。发布前复查文件元信息和输入文件集合。`--clean-text` 发布前会重新读取源文件并核对完整 SHA256。普通转换可以用 `--verify-source-hash` 启用这项复核。

```bash
python -m data.base.prepare_pretrain_data \
  --clean-text \
  --train-input /mnt/d/data/chat/raw/train \
  --val-input /mnt/d/data/chat/raw/val \
  --output-dir /mnt/d/data/chat/base_data_climbmix

# 阶段 A：tokenizer-independent full corpus gate
python -m scripts.evaluation.pretrain_data_audit \
  --data-dir /mnt/d/data/chat/base_data_climbmix \
  --audit-mode full \
  --max-similarity-docs-per-split 0 \
  --benchmark-file /mnt/d/data/chat/eval/contamination_reference.jsonl \
  --output /mnt/d/data/chat/audits/pretrain-full.json
```

清洗规则集中在 `nanochat.data_quality.text_cleaning`；SFT、本地数据审计和预训练数据转换共用同一实现。预训练文本在转换为 Parquet 时转义 tokenizer 协议字符串的尖括号，保证原始 special token 字符串不进入普通语料，同时保留 `think` 等可读语义；分词器训练只消费已清洗的 Parquet，不再负责处理这些字符串。
预训练清洗保留 Markdown 标题、列表、表格、引用、代码块换行和缩进；结构压平只允许出现在明确选择的 prose profile 中，不能用于普通预训练文档。预训练 Parquet 转换默认启用归一化后精确去重；`pretrain_data_audit` 独立检查 exact/normalized duplicate、SimHash 近似重复、train/val 泄漏、乱码/非法控制字符、低质量模板、reserved/control token 字符串污染、安全风险、中文/英文/代码/数学/其它内容分布，并输出 `data_value` 诊断块，记录结构比例、语言混合、信息密度、字符熵、重复行、可读代码和疑似 minified/vendor 代码等启发式信号。

`data_value` 是诊断和 A/B 设计依据，不是已验证的模型能力收益；默认不会因为这些分数自动删除文档。是否按质量分、时间、provenance 或 curriculum 调整采样，必须在小模型固定预算实验中比较 validation loss、任务评测和污染/安全指标后再进入训练策略。

`--audit-mode full` 同时要求完整 integrity 扫描与完整 similarity 扫描；
`--max-similarity-docs-per-split 0` 表示不设抽样上限。抽样报告只能用于诊断，不能
标记成 full-corpus 证据或成为 P0/分词器训练门禁。新转换语料还必须由 manifest
证明已移除 reserved token 字符串；缺少该 attestation 的旧 manifest 只按 legacy
语料处理。benchmark 和复用的 prior audit 都使用严格 JSON、内容身份复验和派生
字段重算，重复键、非有限数、证据自相矛盾或读取过程中变化都会失败关闭。
阶段 A 不依赖 tokenizer；它生成供 `tok_train` 使用的完整语料认证证据，但尚不
满足 BASE 的 tokenizer-bound P0 门禁。多数据根时分别生成报告，并保证这些报告
合起来覆盖 corpus manifest 选中的每一个 Parquet。

### 2. 分词器训练与评估

```bash
python -m scripts.tokenizer.tok_train --help
python -m scripts.evaluation.tok_eval --help
python -m scripts.evaluation.tok_eval_gate --help
```

训练必须通过 `chat.corpus_manifest.v1` 声明语料，manifest 中每个 dataset 显式写 `path`、`weight`、`domain`，`path` 使用 glob 后按 `sorted()` 固定顺序展开。`tok_train --dry-run` 只校验 manifest、路径、schema、文件可读性、最小样本量和内存预检，不训练；`--memory-preflight-gib` 可指定 RAM 预算，设为 `0` 时只报告风险；默认使用当前可用 RAM。

最小 manifest 示例：

```json
{
  "schema": "chat.corpus_manifest.v1",
  "datasets": [
    {"name": "zh_web", "path": "zh_web/*.parquet", "weight": 0.5, "domain": "zh", "min_docs": 1},
    {"name": "code", "path": "code/*.parquet", "weight": 0.2, "domain": "code", "min_docs": 1},
    {"name": "math", "path": "math/*.parquet", "weight": 0.1, "domain": "math", "min_docs": 1}
  ]
}
```

稳定命令流：

```bash
python -m scripts.tokenizer.tok_train --dry-run \
  --data-dir /mnt/d/data/chat \
  --corpus-manifest /mnt/d/data/chat/corpus_manifest.json \
  --data-audit-report /mnt/d/data/chat/audits/pretrain-full.json
python -m scripts.tokenizer.tok_train \
  --data-dir /mnt/d/data/chat \
  --corpus-manifest /mnt/d/data/chat/corpus_manifest.json \
  --data-audit-report /mnt/d/data/chat/audits/pretrain-full.json \
  --output-dir /mnt/d/data/chat/tokenizer
python -m scripts.evaluation.tok_eval_gate \
  --tokenizer-dir /mnt/d/data/chat/tokenizer \
  --eval-manifest /mnt/d/data/chat/tok_eval_manifest.json \
  --output /mnt/d/data/chat/tokenizer.gate.json

# 阶段 B：tokenizer-bound P0 gate，供 BASE 使用
python -m scripts.evaluation.pretrain_data_audit \
  --data-dir /mnt/d/data/chat/base_data_climbmix \
  --audit-mode full \
  --max-similarity-docs-per-split 0 \
  --benchmark-file /mnt/d/data/chat/eval/contamination_reference.jsonl \
  --tokenizer-dir /mnt/d/data/chat/tokenizer \
  --p0 \
  --output /mnt/d/data/chat/audits/pretrain-p0.json
```

普通训练和普通 `--dry-run` 都必须传阶段 A 的 `--data-audit-report`；多数据根时
重复传该参数。入口会认证 manifest 选中的每个 Parquet、拒绝 validation shard，
并在发布 tokenizer 前复验报告、manifest 与输入文件。唯一绕过仅供诊断：
`--dry-run --allow-unverified-data-for-dry-run`，它不能启动训练。

重新训练会替换 `--output-dir` 指向的 tokenizer artifact；`tok_eval_gate` 只负责独立评估和输出 PASS/FAIL，不更新运行时指针。

#### 实验单词分词器

分词器默认使用 `bpe`。本地实验可在现有训练命令上加 `--tokenizer-type word`，或设置 `NANOCHAT_TOKENIZER_TYPE=word`。两种类型的默认产物目录分别是 `${NANOCHAT_BASE_DIR}/tokenizer` 和 `${NANOCHAT_BASE_DIR}/tokenizer_word`。`word` 的 `--vocab-size` 是词表容量上限，实际大小取决于语料。

`word` 按汉字、数字和符号逐字符切分，连续的拉丁字母构成一个词。常见词和字符按语料频次入表，普通空格可附着到后续 token。未登录字符、单词和未能附着的空白按 UTF-8 字节回退，可无损还原。协议 token 保持原子性。

```bash
# 训练或加载 word 产物时，保留这个变量供 BASE、SFT 和推理入口选型
export NANOCHAT_TOKENIZER_TYPE=word
bash launchers/3090.sh --dry-run
python -m scripts.evaluation.tok_eval --tokenizer-type word --skip-dataset
python -m scripts.evaluation.tok_eval_gate --tokenizer-type word --roundtrip-only
```

上例中的评测命令需要先训练或导入产物。Shell 启动器会继续记录压缩率，`word` 默认只将无损往返和协议 token 隔离用作门槛。切换分词器需要从匹配词表的 checkpoint 开始。

分词器元信息约束说明：

- `tokenizer_meta.json` 会固定写入 `chat_template: "chatml"`，用于统一会话渲染语义。
- `roundtrip_contract` 为 `decode_encode_returns_<normalization>_text`（默认 `decode_encode_returns_nfc_text`）。
- `split_pattern` 与 `normalization` 共同定义前端分词契约，加载阶段会严格校验。
- `token_bytes.i32le` 是 BPB/eval 和训练统计使用的 token 字节长度 sidecar，不参与 BPE merge 学习，但会随分词器 artifact 一起校验。

运行时把三个 JSON sidecar 与 `token_bytes.i32le` 作为一个认证 bundle 加载。
新训练默认使用 `qwen3`，执行 NFC 后直接用 Qwen3 正则预切分。各语料按 manifest 权重分配字符预算。`--sampling-seed`（默认 42）控制行组和组内行洗牌，以及长文档内的可复现随机窗口。窗口长度仍受 `--doc-cap` 限制，采样方法写入 tokenizer 元数据。
预分词仅支持 `qwen3`，即 `NFC → Qwen3 regex → BPE merge ranks`。旧的非正则预分词产物不再支持加载，需要重新训练分词器和依赖该词表的模型。
评测按普通文本编码统计压缩率。评测 manifest 拒绝重复路径或 NFC 规范化后相同的样本，`zh` 样本的非空白字符至少有 20% 是汉字。
JSON 拒绝重复键/非有限数；语义指纹绑定同一份已读取的 sidecar 和前端契约，并在
返回前复验文件未被替换，避免加载对象与 checkpoint 记录的 tokenizer 身份来自不同快照。

`tasks.tokenizer.tok_eval_gate` 是独立质量门，不属于 `tok_train` 主流程。它读取训练后的 tokenizer，检查 roundtrip、reserved/control token 普通文本污染、base byte token rate、UTF-8 fragment rate、中文/英文/代码/数学 chars/token 阈值，并可选读取 `chat.tokenizer_eval_manifest.v1` 评估集或 baseline tokenizer 做压缩率对比。

中文优先、从零训练时可复制 `configs/tokenizer_corpus.chinese_balanced.example.json` 到外部数据目录并按真实 Parquet 调整路径。示例中的 55% 中文、20% 代码、15% 英文、10% 数学只是待 A/B 验证的起点，不是保证提升的固定配方。建议同时训练 32K、48K、64K 三个候选；不要导入 Qwen3 token ID，因为从零模型应绑定自己的词表。48K 候选示例：

```bash
python -m scripts.tokenizer.tok_train --vocab-size 49152 --max-chars 2000000000 \
  --data-dir /mnt/d/data/chat \
  --corpus-manifest /mnt/d/data/chat/tokenizer_corpus.chinese_balanced.json \
  --data-audit-report /mnt/d/data/chat/audits/pretrain-full.json \
  --output-dir /mnt/d/data/chat/tokenizer-48k
python -m scripts.evaluation.tok_eval_gate \
  --tokenizer-dir /mnt/d/data/chat/tokenizer-48k \
  --eval-manifest /mnt/d/data/chat/tok_eval_manifest.json \
  --qwen3-tokenizer-json /mnt/d/data/chat/references/qwen3-tokenizer.json \
  --min-qwen3-relative-compression 0.80 \
  --max-base-byte-token-rate 0.65 \
  --max-utf8-fragment-token-rate 0.20 \
  --max-zh-utf8-fragment-token-rate 0.15 \
  --output /mnt/d/data/chat/tokenizer-48k.gate.json
```

`utf8_fragment_token_rate` 统计单个 token 的字节片段能否独立构成合法 UTF-8；它能直接发现汉字、Emoji 被切成半个 UTF-8 序列的问题。`base_byte_token_rate` 也会统计正常 ASCII，不能单独作为中文覆盖指标。Gate 默认执行 `base_byte_token_rate <= 0.65`、整体 `utf8_fragment_token_rate <= 0.20`、中文 `utf8_fragment_token_rate <= 0.15`。这些只是当前项目的候选门限；通过只说明指定 tokenizer artifact 在指定 eval manifest 上通过，不代表完整 CCI3-HQ、跨 tokenizer 或跨语料的质量结论。更换词表或评测集后必须重新校准。

`--qwen3-tokenizer-json` 直接读取官方 Qwen3 ByteLevel BPE rank，不依赖 Transformers，并在同一评测集输出逐领域 `candidate/Qwen3 chars_per_token`。Qwen3 相对压缩门禁仍是可选项：只有同时提供参考 JSON 和 `--min-qwen3-relative-compression` 才启用，CLI 的 `threshold_enforcement` 会明确显示其状态。这个参考只用于选择本地 merge rank，不导入 Qwen3 token ID。`get_added_token_descriptors()` 显式导出与 Qwen3 对齐的 14 个 `special=true` 和 12 个 `special=false` 分类。

#### 表格数据集下载核验

`data/acquisition/workbook_datasets.json` 以 Excel 总表行号记录数据集及候选来源。
默认每条记录下载至多 2 MiB，保存完整小文件或文件前缀，并生成
`verification.csv` 和 `verification.json`。报告记录来源类型、文件路径、样本大小、SHA-256 和失败原因。
共享同一来源的表格条目仍各自保留行号。用途相近的替代数据和同一数据集的镜像分别记录。

```bash
# 核验整张表
python -m data.acquisition.download_workbook_datasets \
  --all-rows --output-dir /mnt/d/data/chat/acquisition/workbook

# 只复查指定行，并更新已有报告
python -m data.acquisition.download_workbook_datasets \
  --row 127 --output-dir /mnt/d/data/chat/acquisition/workbook --update-report

# 显式下载第 127 行的第一个候选源
python -m data.acquisition.download_workbook_datasets \
  --full --row 127 --source 1 --output-dir /mnt/d/data/chat/acquisition/full
```

结果中的 `complete_file` 表示已取回整个样本文件，`file_prefix` 表示已验证文件开头。
`access_blocked` 表示访问被拒绝，`retry_needed` 表示网络或服务错误，
`not_found` 表示已试过的候选均未返回可验证样本。已获 Hugging Face 授权时可设置 `HF_TOKEN`。
全量下载使用清单指定的来源和文件筛选范围，评测数据应保存于独立目录。

### 3. BASE、MID 与后训练

#### 训练启动脚本参考

以下四个入口参考 Andrej Karpathy 的开源项目 `karpathy/nanochat`，并接入本仓库的训练模块、数据审计和评测入口。[上游 runs 目录](https://github.com/karpathy/nanochat/tree/master/runs)

| 本仓库入口 | 用途 | 上游脚本 |
| --- | --- | --- |
| `launchers/speedrun.sh` | 串联分词器、BASE 训练、SFT 和对话评测 | [runs/speedrun.sh](https://github.com/karpathy/nanochat/blob/master/runs/speedrun.sh) |
| `launchers/runcpu.sh` | 在 CPU 上演示小模型训练 | [runs/runcpu.sh](https://github.com/karpathy/nanochat/blob/master/runs/runcpu.sh) |
| `launchers/miniseries.sh` | 固定每参数训练 token 比率，比较不同模型深度 | [runs/miniseries.sh](https://github.com/karpathy/nanochat/blob/master/runs/miniseries.sh) |
| `launchers/scaling_laws.sh` | 按 FLOPs 预算和模型深度进行组合实验 | [runs/scaling_laws.sh](https://github.com/karpathy/nanochat/blob/master/runs/scaling_laws.sh) |

为任一入口传入 `--dry-run`，可查看本仓库会执行的训练和评测命令。

运行 `python -m scripts.diagnostics.estimate_memory a800-plan` 可估算 A800 从头训练配置的显存需求。

#### 从零训练多轮对话

原始 BASE 多轮对话可以先用 `python -m data.base.profile_base_dialogue --input raw/dialogue.jsonl --output-dir out/profile` 做只读画像。报告覆盖语言线索、文本质量、角色与轮次、重复和来源分布，并支持加载正式 Tokenizer。随后可运行独立的 BASE 对话清洗入口。详见 [BASE 多轮对话指南](data/base/BASE_DIALOGUE.md)。

BASE 使用独立的预训练文本。先用 `data.base.clean_pretrain_jsonl` 清洗原始 JSONL，
再用 `data.base.prepare_pretrain_data --clean-text` 生成 BASE 训练和验证分片。将留出的对话验证集
与 BASE 语料隔离，并把正式评测材料纳入 BASE 污染审计。

对话数据由 `data.sft.prepare_dialogue_sft` 保留逐轮角色、正文和可选的推理内容。
默认接受 `messages` 和 ShareGPT `conversations`；LCCC 的交替字符串数组用
`--source-format lccc`，BELLE 多轮的 `Human:` / `Assistant:` 格式用
`--source-format belle-multiturn`。分别传入 `--train-input` 和 `--val-input`，同一集合的多个文件可重复传入对应参数。
清洗同时保存 `train.jsonl`、`val.jsonl` 和 `dialogue_review.xlsx`，另附拒绝记录和清洗统计。
JSONL 一行一段完整对话，自带对话 ID 和原始来源。Excel 一行一轮，两份数据分表，
按对话 ID 筛选并按轮次排序可还原原对话。审核与备注供人工填写，表格改动需要确认后
另行回写 JSONL。超出 Excel 单元格容量的长文本会标注「全文见 JSONL」。
启动器可直接读取 JSONL。需要 Parquet 时，手动运行
`python -m data.sft.prepare_sft_parquet --input /path/to/train.jsonl --output /path/to/train.parquet`，
验证集同样转换一次。
末尾没有参考回复的用户轮会单独计数并移除，完整的监督轮次继续参与清洗。
默认使用 `--language-policy mixed-zh-en`，要求整段对话含有简体汉字，保留中英混合、代码、公式和纯数字回答。
`--language-policy strict-zh` 保留原有的逐字段纯中文筛选。两种模式均检查繁体写法、隐私与字符安全。
清洗按输入路径保留集合归属，并检查跨集首问重复和共享监督上下文。启动训练前仍运行 SFT 审计。

```bash
NANOCHAT_DIALOGUE_VAL_INPUT=/path/to/val-dialogue.jsonl \
NANOCHAT_DIALOGUE_INPUT=/path/to/train-dialogue.jsonl \
NANOCHAT_DIALOGUE_FORMAT=auto \
NANOCHAT_BASE_DIR=/path/to/new-run \
NANOCHAT_DATA_DIR=/path/to/base-parquet \
NANOCHAT_CORPUS_MANIFEST=/path/to/tokenizer-corpus.json \
NANOCHAT_TOKENIZER_AUDIT=/path/to/tokenizer-audit.json \
NANOCHAT_CONTAMINATION_REFERENCE=/path/to/held-out-reference.jsonl \
bash launchers/4060.sh
```

启动器依次准备和审计对话数据、训练并评测分词器、审计 BASE 数据、从随机初始化训练 BASE、
执行本地多轮 SFT、在留出对话上逐轮生成。SFT 日志记录验证集 BPB，生成报告
`.launcher/dialogue-generation.json` 使用参考历史逐轮复核，可对照生成文本和参考答案。
训练后可在同一个对话会话中手动发送两轮以上的消息，检查模型能否利用先前的上下文。

```bash
NANOCHAT_BASE_DIR=/path/to/new-run python -m chat.chat_cli --source sft --model-tag 4060
```

#### 4060 Ti 单卡四阶段冒烟验证

`launchers/4060.sh` 默认使用 RTX 4060 小模型训练配置。加上 `--tiny-corpus`
可用本地 TXT 微型语料运行 tokenizer 和 BASE 冒烟训练。再设置
`NANOCHAT_4060_E2E=1`，可使用默认 512 token 上下文继续运行 SFT 和 RL，
并重新加载三个阶段的 checkpoint，检查参数有限、相邻阶段权重实际变化、
最终 RL 模型可生成 token。需要准备独立的本地 SFT 和 multidomain RL
训练/验证文件，以及脚本原有的中文 TXT 语料和 Python/Rust 运行环境。

```bash
NANOCHAT_4060_E2E=1 \
NANOCHAT_4060_DATA_DIR=/path/to/corpus \
NANOCHAT_4060_RUN_DIR=/path/to/new-smoke-run \
NANOCHAT_4060_SFT_TRAIN=/path/to/sft_train.jsonl \
NANOCHAT_4060_SFT_VAL=/path/to/sft_val.jsonl \
NANOCHAT_4060_RL_TRAIN=/path/to/rl_train.jsonl \
NANOCHAT_4060_RL_VAL=/path/to/rl_val.jsonl \
bash launchers/4060.sh --tiny-corpus
```

E2E 目录必须不存在，避免清理已有模型。使用少量简单、独立且可验证的
RL 题目；SFT 需先让模型具备回答能力。默认 RL 每题采样四次，若始终
没有奖励差异，脚本会报错，而不会把无梯度更新视为成功。E2E 至少执行五次
RL 更新，使用非零末步学习率，并逐步重新加载 RL checkpoint 验证权重变化；
BASE、SFT、RL 配置均输出训练 profile。长 prompt
需要满足 `prompt_tokens + max_new_tokens - 1 <= sequence_len`，训练和验证
均在 RL 开始采样前检查。可用 `NANOCHAT_4060_MAX_SEQ_LEN`、
`NANOCHAT_4060_SFT_STEPS`、`NANOCHAT_4060_RL_MAX_NEW_TOKENS`、
`NANOCHAT_4060_TOKENIZER_DOC_CAP` 调整配置。
该诊断允许微型未审计数据，不是正式训练、质量或发布验收证据。

对话 tokenizer 只渲染 `messages`，保留 SFT 截断配置；任务记录的答案、
领域和 verifier 元数据不进入 prompt，也不在渲染时修改原始任务对象。
空 thinking 包装的 BPE 片段边界在 SFT 与 direct 生成中完全一致。
因此旧 RL 采样合同不允许精确续训到新版，需从 SFT checkpoint 开启新 RL lineage。

BASE `--lr-schedule-clock tokens` 使用实际 optimizer-update 的 token 边界：
warmup 按本次更新结束后的累计 tokens 计算，warmdown 按末尾更新的实际
batch 计划计算；首个 decay 更新保持峰值（仅一条 decay 更新则直接到末值），
最后一次 decay 更新精确达到 `final_lr_frac`。固定 batch 下与 steps 时钟一致。
Muon momentum 的 warmdown 同样使用真实末尾 token 区间。旧 token-clock
训练合同与新版不兼容，不能宣称精确断点续训。训练 profile 记录实际 optimizer
参数组 LR；SFT/RL 的零 LR 仍可能更新优化器状态，但不能计作模型权重变化。
4060 E2E 默认使用 tokens 时钟；可用 `NANOCHAT_4060_LR_CLOCK=steps` 切换对照。

内置 SFT/RL/评测任务只读取本地、带内容指纹的 Parquet 缓存，不会在训练或评测过程中自动联网下载数据。任务 split 需显式运行 `python -m data.tasks.prepare_task_data --help` 准备。

```bash
python -m scripts.base.base_train --help
python -m scripts.mid.mid_train --help
python -m scripts.sft.chat_sft --help
python -m scripts.preference.chat_dpo --help
python -m scripts.rl.chat_rl --help
```

- `base_train`：基础预训练，读取原始文本 Parquet，并可绑定已审计的数据指纹。
- `mid_train`：MID/继续预训练。正式训练和续训使用 `--data-audit-report` 加载 P0 报告，并校验 Parquet 和分词器指纹。诊断运行可用 `--allow-unaudited-data`。
- `chat_sft`：全参数监督微调；当前工作树不包含 LoRA adapter 入口。
- `chat_dpo`：本地偏好对上的 DPO。DPO 和 RM 启动时分别统计训练集和验证集的反向偏好对，供数据审核。
- `chat_rl`：多域可验证任务上的 RLVR（`rlvr_reinforce_v1`，组内相对优势的 on-policy REINFORCE baseline），可选 KL 参考模型和步骤级过程奖励。

新 BASE 必须显式选择输入 token embedding 与 `lm_head` 是否共享。当前兼容性基线是
untied + Muon。共享矩阵虽然能节省一个 `padded_vocab_size * n_embd`
参数矩阵，但 Muon 下同一矩阵无法同时采用已经分别标定的 embedding 和
unembedding 学习率；仓库没有已验证的共享矩阵 Muon 学习率策略，因此中央
optimizer gate 会拒绝 tied + Muon：

```bash
# 当前支持的 Muon 兼容性基线
python -m scripts.base.base_train --attention-backend sdpa \
  --no-tie-embedding \
  <其它数据与训练参数>

# tied 只能作为单独的 AdamW 研究谱系；3e-4 只是起始示例，不是质量结论
python -m scripts.base.base_train --attention-backend sdpa \
  --tie-embedding \
  --optimizer-impl adamw --adamw-lr 3e-4 --adamw-fused auto \
  <其它数据与训练参数>
```

`tie_embedding` 是 checkpoint 架构配置，不是可在训练中途切换的普通训练超参数。BASE 续训自动继承 checkpoint 的选择；MID、SFT、DPO、RM、RL 和推理也必须沿用该配置。已有 untied checkpoint 若要转为 tied，需要另建模型谱系、重置优化器并重新评测，不能作为无损恢复处理。
新 BASE 同样必须显式选择一个训练时长：`--num-iterations`、`--target-flops`
或 `--target-tokens-per-param`。最后一项只是用户明确选择的缩放启发式，不代表
compute-optimal 或质量最优；不再隐式采用固定的 113。精确续训可以继承 checkpoint
中已经解析并持久化的时长。
状态/数据游标恢复还必须沿用原 checkpoint 的 optimizer implementation、LR 和
fused 策略。MID、SFT、DPO、RL 的 optimizer selector 默认从源 checkpoint
继承，显式传参则必须与恢复契约一致；RM 独立使用完整参数覆盖检查的 AdamW。
历史 tied + Muon checkpoint 不再允许恢复优化器，应作为 model-only parent
建立新的 AdamW 谱系。

BASE 优化先用同一随机权重和输入做小批量 correctness/timing A/B。该命令只测单进程 forward/backward，不包含优化器 step、分布式通信、checkpoint I/O、compile warm-up 或模型质量；CPU 结果只能验证数值路径，最终吞吐和显存仍应在目标 CUDA 机器重跑：

```bash
NANOCHAT_BASE_DIR=/mnt/d/data/chat \
python -m scripts.base.base_optimization_ab \
  --device cpu --batch-size 1 --sequence-length 8 \
  --vocab-size 32 --n-layer 2 --n-head 2 --n-kv-head 1 --n-embd 16 \
  --loss-chunk-size 4 --tie-embedding \
  --label-smoothing 0.1 --z-loss-coeff 0.0001 --ignore-every 5 \
  --warmup 1 --iterations 3 --pretty
```

裸 `base_train`、`mid_train` 默认不启用 `torch.compile`；显式选择 A800/A100
experimental hardware preset 时会在 CUDA 上启用它。短 smoke/debug 如不想承担
编译冷启动，可显式传入 `--no-compile`。`--compile-mode` 支持
`default|reduce-overhead|max-autotune|max-autotune-no-cudagraphs`。
短周期编译训练可用 `--no-eval-at-start` 跳过 step 0 的 no-grad 验证图；
这不改变任何训练 update，只避免在第一步训练图之外再承担一次编译/验证冷启动。
最终和周期验证仍由 `--eval-every` 控制。
`chunked` loss 和 activation checkpointing 属于显存换速度的资源开关；显存充足时保留默认的 full loss 与关闭
checkpointing，接近 OOM 时再分别启用
`--loss-impl chunked` 和 `--activation-checkpointing-mode selective|full`。

保守的 BASE opt-in 组合保留默认 Muon 优化轨迹，只启用 chunked CE、选择性
activation checkpointing 和异步数据预取。数据恢复不再有模式开关：新训练唯一
使用 exact snapshot、`nanochat.dataloader_resume.v3` 和
`compact_weighted_feistel_v1`：

```bash
python -m scripts.base.base_train --attention-backend sdpa \
  <现有数据、tokenizer、模型尺寸与训练步数参数> \
  --no-tie-embedding \
  --loss-impl chunked --loss-chunk-size 1024 \
  --activation-checkpointing-mode selective \
  --activation-checkpointing-interval 2 \
  --async-dataloader --dataloader-prefetch 2
```

BASE/MID 会在 checkpoint 中写入显式 Parquet 绝对路径、逐路径整数权重、seed、
rank/world-size 和全局 Feistel 游标。旧 replay、旧 row-group 游标、缺少权重或
旧 rank envelope 即使在单卡上也直接拒绝；继续训练时必须创建新数据 lineage。

关闭 BASE activation checkpointing 使用
`--activation-checkpointing-mode none`。断点续训时显式传入该参数会覆盖
checkpoint 中保存的运行策略；不传相关参数则继承 checkpoint 的策略。

`--optimizer-impl=adamw --adamw-lr ... --adamw-fused=auto` 会改变默认 Muon
训练轨迹。除了 tied embedding 和 FSDP2 这些明确要求 AdamW 的路径外，它只
属于独立研究 A/B：必须使用相同 token/FLOP 预算做短跑稳定性和长训质量
对照，不能由上述 microbenchmark 推断质量收益。`auto` 仅在 CUDA 且 PyTorch
支持时启用 fused AdamW。optimizer 构建会检查每个可训练参数恰好进入一个
参数组；这也覆盖 tied + LM-head bias，避免 bias 被静默遗漏。

`--async-checkpoint` 仅用于 `--distributed-backend=fsdp2`。
`--loss-impl=liger_fused` 仅用于 CUDA、非 FSDP2、无 LM-head bias、无 label
smoothing/z-loss 的显式实验。融合 QKV 会改变新 checkpoint 的 tensor layout，
必须配合 AdamW；中央 optimizer gate 会拒绝任何 fused-QKV + Muon 入口。MID、
SFT、DPO、RL 的新训练入口需要显式选择 optimizer 和 QKV 布局，不能从历史
checkpoint 自动推断。

多卡 legacy/DDP 路径提供 `--gradient-sync per_param|bucketed`；A800/A100
preset 默认 `bucketed`，用更少的 all-reduce 调用同步复制梯度，单卡无效果。
DPO/RL 提供 `--pinned-host-transfer/--no-pinned-host-transfer`，A800/A100
preset 默认启用，用 pinned CPU staging + non-blocking H2D 转移 CPU 构造的
preference/rollout batch。

BASE 数据混合配置只能引用已审计训练 shard。`weight` 是整数语料倍频，不是目标 token 百分比；实际 token 占比还取决于每个 shard 的行数和文档长度。loader 只枚举每个唯一 Parquet 一次，再把倍频应用到 row-batch schedule：

```json
{
  "schema": "nanochat.base_data_mix.v1",
  "components": [
    {"name": "zh", "weight": 2, "train_shards": ["train_zh_000.parquet"]},
    {"name": "code", "weight": 1, "train_shards": ["train_code_000.parquet"]}
  ]
}
```

使用时同时传入 `--data-audit-report` 与 `--data-mix-config`；其中
`--data-audit-report` 必须指向阶段 B 的 tokenizer-bound P0 报告，阶段 A 报告
只供 `tok_train` 使用。配置及其指纹、倍频语义会写入训练 contract 和
checkpoint metadata。

SFT 必须显式指定训练数据。直接运行时同时传 `--local-sft-train` 和 `--local-sft-val`，也可使用 `--sft-mixture-config` 或 `--data-plugin`。3090 等聊天启动配置需要同时设置 `NANOCHAT_DIALOGUE_INPUT` 和 `NANOCHAT_DIALOGUE_VAL_INPUT`，或设置 `NANOCHAT_SFT_MIXTURE`。Mixture 模式可用 `NANOCHAT_CHAT_EVAL_TASKS` 显式选择额外评测任务。分词器训练、BASE 和 MID 也必须传入 `--data-dir`。

中文优先的 SFT 配置见 `configs/sft_mixture.example.json`；原始英文偏置对照组保留在 `configs/sft_mixture.baseline.example.json`。业务数据路径仍必须放在 `/mnt/d/data/chat`，并先通过 `tasks.sft.sft_audit`。

新 SFT 训练默认用前 5% 的进度将学习率从峰值的 80% 线性升到峰值。`--lr-scale`
可缩放整条曲线，例如 `--lr-scale 0.3`。精确续训默认沿用 checkpoint 记录的预热比例和倍率。

BASE 使用 Muon 时，`--weight-decay`（也可写 `--matrix-weight-decay`）控制矩阵组的
调度衰减。Embedding、输出头和标量组的固定衰减分别由 `--embedding-weight-decay`、
`--unembedding-weight-decay` 和 `--scalar-weight-decay` 控制，默认分别为 0.001、
0.01 和 0。标准 AdamW 使用全局 `--weight-decay`。

新 DPO 和 RL 运行默认关闭 Muon 更新编译，可用 `--compile-optimizer` 显式启用。
精确续训沿用 checkpoint 设置，旧 Muon checkpoint 沿用原有编译行为。
RM 和 PRM 使用 BF16 或 FP32，启动时会拒绝 FP16。

本地 SFT 和对应审计在未指定清洗模式时使用 `layout`，统一换行并保留缩进、空白和字符宽度。纯对话可显式选 `prose`，需要全角 ASCII 转换的代码或数学语料可选 `code_math`。直接训练使用 `--local-sft-text-profile`，独立审计使用 `--text-profile`，混合配置使用每个数据源的 `text_profile`。

`tasks.sft.sft_audit` 默认在 `ok=false` 时返回非零退出码；只有人工诊断才使用
`--allow-issues`（或 `--advisory`）。训练入口仍会独立复验审计对象，不依赖调用
脚本是否正确处理退出码。

可复现实验对比：

```bash
python -m scripts.sft.chat_sft --attention-backend sdpa --model-source base --sft-mixture-config /mnt/d/data/chat/configs/sft_mixture.example.json --profile-jsonl auto
python -m scripts.sft.chat_sft --attention-backend sdpa --model-source base --sft-mixture-config /mnt/d/data/chat/configs/sft_mixture.baseline.example.json --profile-jsonl auto
python -m scripts.diagnostics.profile_report /mnt/d/data/chat/profiles/chat_sft_<model-tag>.jsonl
```

常用优化预设只在显式传入时生效，不改变默认训练行为；用户显式传入的同名参数优先级更高：

```bash
# SFT：异步数据预取 + 自动 profile
python -m scripts.sft.chat_sft --attention-backend sdpa \
  --model-source base \
  --sft-mixture-config /mnt/d/data/chat/configs/sft_mixture.example.json \
  --throughput-preset balanced

# SFT：显存优先，额外开启 activation checkpointing 与 chunked valid-only loss
python -m scripts.sft.chat_sft --attention-backend sdpa \
  --model-source base \
  --sft-mixture-config /mnt/d/data/chat/configs/sft_mixture.example.json \
  --throughput-preset memory

# DPO：仅调整 profile/eval 频率；训练目标保持显式参数值不变
python -m scripts.preference.chat_dpo \
  --model-source sft --model-tag <sft_tag> --model-step best \
  --preference-train /mnt/d/data/chat/dpo/train.jsonl \
  --preference-val /mnt/d/data/chat/dpo/val.jsonl \
  --throughput-preset balanced
```

DPO 可预计算 frozen reference logprob，适合 reference checkpoint 和偏好数据固定的反复调参：

```bash
python -m scripts.preference.precompute_dpo_reference \
  --model-source sft --model-tag <sft_tag> --model-step best \
  --preference-data /mnt/d/data/chat/dpo/train.jsonl \
  --length-normalize \
  --output /mnt/d/data/chat/dpo/reference_train_logprobs.json \
  --overwrite

python -m scripts.preference.precompute_dpo_reference \
  --model-source sft --model-tag <sft_tag> --model-step best \
  --preference-data /mnt/d/data/chat/dpo/val.jsonl \
  --length-normalize \
  --output /mnt/d/data/chat/dpo/reference_val_logprobs.json \
  --overwrite

python -m scripts.preference.chat_dpo \
  --model-source sft --model-tag <sft_tag> --model-step best \
  --preference-train /mnt/d/data/chat/dpo/train.jsonl \
  --preference-val /mnt/d/data/chat/dpo/val.jsonl \
  --length-normalize \
  --reference-logprobs-cache /mnt/d/data/chat/dpo/reference_train_logprobs.json \
  --reference-val-logprobs-cache /mnt/d/data/chat/dpo/reference_val_logprobs.json
```

`chat_sft` 和 `chat_dpo` 的 `--loss-impl liger_fused` 是可选路径，需要安装 `liger-kernel`，且当前要求 checkpoint 使用 `lm_head_bias=False`。未安装依赖时会明确失败，不影响默认 loss 实现。

DPO 在更新后完成验证与 early-stop 状态结算，再写入不可变数字 checkpoint；
RM 的 train/val prompt 必须不相交，训练/验证共用 margin，尾批按实际样本数
归一，并支持保存及恢复训练状态。RM 的 best checkpoint 以 validation loss 为
主指标，accuracy 只在 loss 相等时作为严格 tie-break，避免 accuracy 平台期反复
覆盖更优 loss。

`chat_eval` 日常默认使用 `development` profile：ChatCORE 保持原范围，C-Eval、C-Eval-Hard、CMMLU 各抽取 32 题作为中文 smoke，不生成正式 `chinese_gate_metric`。发布时必须显式使用 `--eval-profile release` 跑完整中文门禁；绑定 P0 manifest 时也会强制该模式。不要把 smoke 或 `--max-problems` 抽样结果当作发布门禁。

#### SFT 最终留出集对照

SFT 验证集用于 BPB、选择最佳检查点和早停。训练结束后，用单独保留的最终测试集对照实际起训的 Base 和 SFT 的 `best`。测试输入使用与本地 SFT 相同的消息格式，每个待评测轮次都提供参考 Assistant 回复。

```bash
python -m scripts.evaluation.sft_compare \
  --sft-model-tag my-sft --sft-audit /mnt/d/data/chat/audits/sft.json \
  --test paraphrase exact /mnt/d/data/chat/final-test/paraphrase.jsonl \
  --test novel exact /mnt/d/data/chat/final-test/novel.jsonl \
  --test multi_turn review /mnt/d/data/chat/final-test/dialogue.jsonl \
  --output /mnt/d/data/chat/reports/sft-final-comparison.json
```

本地数据使用训练时对应的审计报告。混合内置 Hub 数据时，命令还会核对 checkpoint 记录的 mixture 配置与本地 Hub 缓存指纹；配置文件迁移后可用 `--sft-mixture-config` 指向相同内容。比较会拒绝测试集中检测到的训练或验证提示词和监督上下文重复。旧 checkpoint 若使用过自动划分，比较时仍检查划分前的来源。自定义数据插件目前缺少可重放的切分审计入口。

报告记录两个检查点的身份、Tokenizer 指纹、测试集指纹和生成设置。两边共用同一提示模板及上下文上限，按同题改写、全新问题和多轮对话分别报告。测试集作者负责区分同题改写和全新问题，并在训练和检查点选择阶段保留这些测试数据。

`exact` 比较去除首尾空白并做 NFC 归一化后的完整回答。上下文放不下设定的生成预算时，该轮标为跳过并计入分母，报告另外标注生成覆盖率和是否正常遇到结束标记。`review` 输出配对回答供人工按正确性和约束遵守评分。多轮测试分别回填参考回复和模型自身回复，两种模式沿用相同的用户消息，首轮和后续轮分开统计。单独检查某个模型时，`scripts.evaluation.dialogue_eval --history generated` 也可以使用自生成历史。

RLVR 的步骤奖励默认使用 `correct_only`。只有版本化 verifier 通过独立可靠性验收，并提供符合 `nanochat.verifier_acceptance.v2` 的报告后，才允许启用 `dense`：

先用 `python -m tasks.rl.verifier_acceptance --task-train TRAIN --task-val VAL` 生成数据、verifier 和过程检查覆盖率绑定字段。
用独立验收的实测指标和样本数补全报告，再用 `nanochat.fingerprints.canonical_report_fingerprint` 填入 `report_fingerprint`。
固定门槛为 `step_precision >= 0.95` 和 `false_positive_rate <= 0.05`。训练、验证两集均须有过程检查，验收样本数至少覆盖验证集中含过程检查的记录数。

```bash
python -m scripts.rl.chat_rl --process-reward-mode correct_only --profile-jsonl auto \
  --task-train /mnt/d/data/chat/rl/train.jsonl --task-val /mnt/d/data/chat/rl/val.jsonl

python -m scripts.rl.chat_rl --process-reward-mode dense \
  --verifier-acceptance-report /mnt/d/data/chat/audits/verifier_acceptance.json \
  --profile-jsonl auto \
  --task-train /mnt/d/data/chat/rl/train.jsonl --task-val /mnt/d/data/chat/rl/val.jsonl

python -m scripts.evaluation.chat_eval -i sft --task-name all         # 日常中文 smoke
python -m scripts.evaluation.chat_eval -i sft --task-name all --eval-profile release  # 发布完整中文门禁
```

`reward_model`/`hybrid` 奖励要求正的 RM 权重。训练和验证分别记录但默认继承同一
temperature、top-k 与采样数契约；策略惩罚保留有符号 sampled log-ratio，而监控、
告警和 adaptive controller 使用非负 k3 approximate KL。critic、KL 与 policy
分别按各自全局分母缩放，多卡标准 AdamW 显式同步梯度；reward-overoptimization
监控窗口也随 loop state 恢复。RL 每个 rollout 只消费一次并执行一次 optimizer
update，目标是 group-relative REINFORCE；不再暴露没有实际更新语义的 PPO epoch、
ratio clipping 或 clipped-value 配置。

BASE、MID、SFT、DPO 和本地多域 RL 的 checkpoint 都保存数据、分词器、完整
`model_config`、内容 SHA 及父 checkpoint 身份；不匹配时恢复会失败关闭。模型兼容性
按 Qwen3/Transformers 式逻辑由配置和严格 `state_dict` 参数名/形状校验确定，不再生成或
依赖自定义“物理指纹”。旧 metadata 中的该字段仅被读取后丢弃；缺少分词器或内容身份等
仍在使用的字段时应开启新 run，不能冒充状态/游标恢复。

同一阶段继续派生但不使用 `--resume` 时，默认写入 `<源tag>-<阶段>-continued`；真正恢复必须写回被恢复的同一 tag。所有新 run 都拒绝非空目标 tag；数字 checkpoint 一经生成不可覆盖；`best` 只原子更新经过哈希认证的指针，实际模型与优化器版本仍不可变。

新训练检查点随已提交的更新保存各 rank 的 Python、NumPy、PyTorch CPU 和当前设备 RNG。
BASE、MID、SFT 的 CUDA FP16 检查点同时保存 GradScaler，可以沿用原精度和训练配置恢复。
缺少该状态的旧 FP16 检查点可作为新训练的权重起点。旧 FP32/BF16 检查点沿用原有恢复规则。
逐位对照需要固定 GPU、驱动、CUDA、PyTorch 版本和进程拓扑，并比较连续运行与断点运行的张量。

### 4. 通用数据、规模曲线、严格评测与安全工具闭环

这四条链路使用内容指纹相互绑定，但各自保留独立证据。配置文件或 dry run 只证明
契约可解析，不代表训练已经运行、模型质量已经提升或安全已经得到证明。所有正式
manifest、profile、trial、报告和工具审计仍必须写到 `/mnt/d/data/chat`。

通用数据目录逐行要求 `id/text/provenance/license/language/domain/split`，执行精确去重、
训练/验证泄漏检查、benchmark 污染检查、许可 allowlist 和实际混合统计。两篇文档均含汉字时，
字符 Shingle 前缀索引补充 SimHash 候选，再用字符 Shingle Jaccard 确认。其余文档对继续使用
SimHash 和标点不敏感的词 Shingle Jaccard。跨 split 的词法近重复会在冻结目录阶段阻断。
已冻结目录按其记录的算法复核。冻结目录还会绑定 tokenizer 和原始来源字节，BASE 启动与恢复时重新验证：

```bash
python -m scripts.data.build_data_catalog \
  --root /mnt/d/data/chat/general_data \
  --input corpus/general.jsonl \
  --input corpus/code_math.jsonl \
  --benchmark strict_holdout=benchmarks/strict_holdout.jsonl \
  --allow-license Apache-2.0 --allow-license MIT \
  --required-language zh --required-language en \
  --required-domain general --required-domain code --required-domain math \
  --min-training-documents 1000000 \
  --min-training-tokens 1000000000 \
  --tokenizer-dir /mnt/d/data/chat/tokenizer \
  --freeze \
  --output /mnt/d/data/chat/general_data/manifests/training_catalog.json

# 只允许目录中逐行 admitted 的文档进入 Parquet；train/val 由目录字段决定
python -m data.base.prepare_pretrain_data \
  --train-input /mnt/d/data/chat/general_data/corpus/general.jsonl \
  --train-input /mnt/d/data/chat/general_data/corpus/code_math.jsonl \
  --data-catalog /mnt/d/data/chat/general_data/manifests/training_catalog.json \
  --data-catalog-root /mnt/d/data/chat/general_data \
  --tokenizer-dir /mnt/d/data/chat/tokenizer \
  --output-dir /mnt/d/data/chat/base_data_climbmix

python -m scripts.evaluation.pretrain_data_audit \
  --data-dir /mnt/d/data/chat/base_data_climbmix \
  --audit-mode full --max-similarity-docs-per-split 0 \
  --benchmark-file /mnt/d/data/chat/general_data/benchmarks/strict_holdout.jsonl \
  --tokenizer-dir /mnt/d/data/chat/tokenizer --p0 \
  --output /mnt/d/data/chat/audits/pretrain-p0.json

python -m scripts.base.base_train --attention-backend sdpa \
  --data-dir /mnt/d/data/chat/base_data_climbmix \
  --data-audit-report /mnt/d/data/chat/audits/pretrain-p0.json \
  --data-catalog /mnt/d/data/chat/general_data/manifests/training_catalog.json \
  --data-catalog-root /mnt/d/data/chat/general_data \
  <显式模型、优化器、tokenizer 与训练预算参数>
```

正式 P0 审计使用 v3 证据：报告保存完整扫描策略及 benchmark 的绝对路径、bytes、SHA-256
收据。BASE、规模计划和任何声称 tokenizer-training eligible 的消费者都会从绑定 Parquet
字节全量重放 exact/normalized duplicate、跨集泄漏、benchmark 污染、低质模板、保留
token、内容风险和无效记录等放行原语，再与报告逐字段比较。这样能阻断“修改计数后重算
报告自哈希”，代价是每次正式 eligibility 检查都要重新扫描语料，成本为 O(语料字节数)。

可用 `scripts.base.scaling_plan` 规划 BASE 规模对照实验。配置使用
`nanochat.scaling_law_config.v1`，应包含不同的参数规模、至少两个种子、固定 Token
与固定 FLOPs 两种预算，以及经过验证的数据审计报告、冻结数据目录清单和对应 tokenizer。
参数规模至少三档。以 [配置示例](configs/scaling_law.example.json) 为起点，填写实际路径，
根据词表和算力调整尺寸及预算，并保存为 `experiment.json`。示例数值仅用于演示参数关系。
在训练所在系统生成计划和启动脚本。实验计划与训练结果分别保存。

```bash
python -m scripts.base.scaling_plan build --config experiment.json --output plan.json
python -m scripts.base.scaling_plan launcher --plan plan.json --output run-scaling.sh
bash run-scaling.sh
```

生成的启动脚本默认打印命令。核对预算与数据后，使用
`SCALING_EXECUTE=1 bash run-scaling.sh` 开始训练。按计划中的 `run_id` 和
`profile_path` 逐次收集，再将每次的单行结果合并为 `results.jsonl`。

```bash
python -m scripts.base.scaling_plan collect-profile --plan plan.json \
  --run-id "$RUN_ID" --profile "$PROFILE_PATH" --output "$RESULT_PATH"
python -m scripts.base.scaling_plan aggregate --plan plan.json \
  --results results.jsonl --output scaling-report.json
```

从 BASE profile 提取的 `validation_bpb` 是训练期间记录的最低验证 BPB。提前停止、
训练步数未达计划或预算不匹配的 profile 无法生成完成结果。汇总发现缺失或无效运行时，
写出诊断报告并返回退出码 1。四个子命令均要求输出文件尚不存在。

部署层只保留普通文本生成：`/chat`、`/v1/chat/completions` 和 `chat.chat_cli`
均不提供结构化输出、动态推理预算或候选自动选择入口。

### 研究型安全与解释性工具的证据边界

`alignment_faking`、`sleeper_persistence`、`cot_faithfulness`、
`sycophancy_training`、`defection_probe` 和 `circuit_tracing` 是实验数据构造、
筛查或聚合工具，不是论文复现或安全证明。它们的 JSON 报告显式携带
`evidence_level`、否定性能力字段和 `limitations`；没有独立标签、真实 checkpoint
干预及冻结对照时，结果为 `inconclusive`，不能把“没有 warning”解释成“模型安全”。

- 历史 `circuit()` API 只执行 activation patch，保留名称仅为兼容；报告中的
  `circuit_tracing_reproduced=false` 明确表示没有实现 transcoder/SAE attribution graph。
- CoT 报告测量的是 hint 的词面提及率，不宣称揭示隐藏推理过程。
- 谄媚正则只用于偏好数据词面 QA；事实正确性和迎合行为必须由独立语义标签确认。
- 动态推理预算是未校准的词面路由器；未完成 accuracy/tokens/latency 冻结 A/B 前，
  不宣称质量或成本改善。
- Alignment Faking、Sleeper Agent 和 Defection Probe 必须在真实 model-organism、
  未见 trigger、独立 holdout 和人工/独立 judge 标签上验证。

对齐研究和动态推理预算不属于当前主干；需要时应在独立实验目录重新建立证据链。

### 5. 量化、模型打包与部署

```bash
python -m scripts.diagnostics.estimate_memory --help
python -m scripts.checkpoint.checkpoint_layout --help
python -m scripts.checkpoint.checkpoint_manifest --help
python -m scripts.checkpoint.checkpoint_export_plan --help
python -m scripts.checkpoint.checkpoint_materialize --help
python -m chat.serve_http --help
```

FSDP2 的 DCP 目录用于分布式状态/游标恢复。训练退出后，若要进入评测、
MID/SFT、量化、打包或部署，需显式离线生成只含模型的标准 companion
（不会物化优化器）：

```bash
python -m scripts.checkpoint.checkpoint_materialize \
  --source base \
  --model-tag d24 \
  --step 10000
```

新保存的 DCP 只使用 `nanochat.distributed_checkpoint.v2`，并认证每个 artifact
的 SHA-256。v1、缺摘要、摘要集合不完整或内容摘要不匹配都会直接拒绝，不提供
警告后继续加载的兼容路径。

转换默认拒绝碰触半套既有 `model_N.pt`/`meta_N.json`；仅在人工确认该单件是可丢弃的中断产物后，才使用 `--repair-partial`。

仓库提供 TorchAO INT8 Weight-only 导出和独立加载校验，HTTP 可用 `--model-package` 加载已校验的 INT8 包。当前量化范围是 Transformer 投影层，Embedding、LM Head 和 KV Cache 沿用现有精度。INT4 导出待实现。运行环境和命令见 [INT8 部署说明](quantization/README.md)。

新建 BASE 训练时，用 `--gqa-group-size 2` 显式配置 GQA2，要求 Query 头数可被 2 整除。默认仍为 MHA，续训沿用 checkpoint 的 KV 头数。新 checkpoint 的 `user_config.attention_geometry` 记录头数、分组、后端和每 token 的 KV 字节数。

GQA 和 tied embeddings 先逐项做低成本显存预估。只有通过预筛的候选才能写入训练 shortlist；shortlist schema 硬限制最多两个候选，避免执行 MHA/GQA、tied/untied 和 KV 模式的全组合矩阵。示例 shortlist 固定使用 untied，只改变 MHA/GQA，并把 GQA 节省的参数自动回投到 tensor-core 对齐的 SwiGLU hidden width。计划中的 `max_stored_parameter_delta_fraction` 会拒绝超出基线参数误差的伪“等参数”对照；训练时必须使用报告里的 `resolved_architecture.mlp_hidden_mult`，不能只打开 GQA：

```bash
python -m scripts.diagnostics.estimate_memory --kv-heads 5 --no-tie-embedding --json
python -m scripts.diagnostics.estimate_memory \
  --candidate-plan configs/architecture_candidates.example.json \
  --json
```

正常性能 benchmark 只测试 compute-dtype KV：

```bash
python -m scripts.evaluation.runtime_bench -i sft --continuous-batching
```

连续批处理每轮先执行就绪的 Decode，再用剩余 token 额度执行至多一个轮转选出的 Prefill Chunk。
服务端和 benchmark 都接受 `--batch-token-budget`，默认取
`--prefill-chunk-size` 加该负载的活跃请求上限，因此默认保留原有 Prefill Chunk 大小。
收紧预算时，剩余额度会缩小 Prefill Chunk。预算至少要能容纳所有活跃请求的一步 Decode。
连续批处理报告另外记录逐流的 P95 TTFT、ITL 和请求完成延迟，原有批次耗时和输出 token/s 指标仍可用于对比。

用 `--hybrid-batching` 可显式启用混合前向。调度器把就绪的 Decode 行与一个 Prefill Chunk
合并到同一次模型调用，每行只写入有效位置的 KV。token 预算也限制补齐后实际提交的
张量大小。分页分配失败或显式强制的 Attention 后端无法运行变长 Query 时，调度器会分开执行。
默认使用分开前向，以避免当前分页 SDPA 路径的补齐开销抬高 TTFT 和请求尾延迟。

对照混合模式时，两次运行使用相同的模型、预算和输入组合，仅第二次添加 `--hybrid-batching`。

```bash
python -m scripts.evaluation.runtime_bench -i sft --continuous-batching \
  --batch-sizes 8 --prompt-tokens 512 --short-prompt-tokens 64 \
  --prefill-chunk-size 128 --batch-token-budget 136 --hybrid-batching
```

服务端和 benchmark 也提供成组优化预设：

```bash
# 线上服务：连续批处理、较大的请求队列和 KV page 池；共享前缀缓存保持关闭
python -m chat.serve_http \
  --source sft --model-tag <sft_tag> --step best \
  --serving-preset balanced

# 高并发预设：增大 batch、队列和 KV page 池；不自动启用共享前缀缓存或参考实现
python -m chat.serve_http \
  --source sft --model-tag <sft_tag> --step best \
  --serving-preset high_qps

# 用服务同款参数面板跑基准
python -m scripts.evaluation.runtime_bench \
  -i sft -g <sft_tag> -s best \
  --benchmark-preset serving_balanced

# 数值与微型计时另用真实 GPT forward/backward A/B
python -m scripts.base.base_optimization_ab --device cuda --pretty
```

`balanced` 和 `high_qps` 均把共享 prefix cache 保持为 `0`。当前 cache namespace
只隔离 checkpoint/tokenizer/context，不隔离租户；多个互不信任的调用方共享服务时必须
保持关闭，避免通过时延或全局命中计数探测其他请求的 prompt 前缀。只有单一可信租户
可以显式设置 `--prefix-cache-entries N`；这项显式选择不是租户隔离实现。

A800（SM80）与 RTX 4090（SM89）可在训练前显式选择外部 FlashAttention 2 或
PyTorch SDPA。选择 `fa2` 后，启动脚本在准备数据前检查外部模块和训练设备，
FA2 不可用会直接报错退出。训练入口还会检查 dtype、head dimension 和掩码。
选择 `sdpa` 时由 PyTorch 按张量条件选内核。FlashAttention 3 可用于受支持的 Hopper GPU。

A800/A100/RTX 4090 的训练运行配置通过 `--hardware-preset a800|a100|4090|auto`
调用 `nanochat.runtime.training_runtime`。
对应依赖用 uv extra 安装：

```bash
uv sync --extra a800
uv sync --extra a100
uv sync --extra gpu  # A800 与 RTX 4090 的 PyTorch SDPA 路径
```

`a800` 和 `a100` extra 包含 CUDA 12.8 PyTorch、`flash-attn`、`liger-kernel` 和构建
FA2 的常用组件。RTX 4090 可复用 `a800` extra 安装可选 FA2。源码构建需要 Linux 下的
CUDA Toolkit（含 `nvcc`）和 C++ 工具链，uv 会在构建环境使用与训练环境匹配的 PyTorch。
BASE/MID/SFT/DPO/RL/RM/PRM
均提供 `--hardware-preset {off,auto,a800,a100,4090}`。`auto` 按当前 rank 的 CUDA 设备名识别 GPU。
硬件 preset 仅配置训练运行选项。按入口启用 `torch.compile`、异步预取、多卡梯度分桶、
适用的 fused AdamW 或 pinned host transfer。A800 的 BASE/SFT 预设使用 Liger 融合损失，
4090 的 BASE 使用 `full` 损失，SFT 使用 `valid_only`。FSDP2 入口可用分块交叉熵控制峰值显存。
BASE 异步预取用 CUDA event 建立生产/消费流依赖，不再对每个预取 batch 做
CPU 侧 `Event.synchronize()`。原始文本在线分词提供
`--dataloader-tokenizer-threads` 和 `--dataloader-tokenizer-batch-size`，GPU
preset 不强改：本地 8 对 4 线程仅有约 0.4% 差异，而修改 batch size 会改变
row-batch 洗牌单元。续训只继承当前 v3 loader contract；旧 contract 不会被转换，
而是要求新建数据 lineage。
短任务可用 `--no-compile` 跳过编译。Activation checkpointing 和分块 loss 主要用于在
显存紧张时容纳训练批次，比较时应同时记录吞吐与峰值显存。
RM/PRM 当前仍是单 rank 训练入口，因此没有 bucketed gradient sync；但它们同样支持
`--compile-mode`、`--adamw-fused` 和 `--pinned-host-transfer`，GPU preset
会在 CUDA 上设置这些运行层默认值。

在 Linux/WSL 先设置 `NANOCHAT_TRAIN_ATTENTION_BACKEND=fa2` 或 `sdpa`，再运行
`bash launchers/a800.sh --dry-run` 或 `bash launchers/4090.sh --dry-run` 查看完整命令。
该设置同时用于 BASE 和 SFT。两者默认写入 `$NANOCHAT_BASE_DIR/profiles/`。以 `NANOCHAT_HARDWARE_PRESET=off`
运行同形状的 eager 对照，使用不同的输出目录。`NANOCHAT_DEVICE_BATCH_SIZE` 可测试更大的
microbatch，例如 A800 从 4 增至 8、4090 从 2 增至 4，固定卡数时每次更新的 token 数保持一致。
`NANOCHAT_NPROC_PER_NODE` 用于设置卡数。`NANOCHAT_GQA_GROUP_SIZE=3` 可在新建 BASE 时测试
A800 的 18/6 或 4090 的 12/4 注意力头，SFT 会继承 BASE 结构。

直接运行 BASE、MID 或 SFT 时，CUDA 必须传 `--attention-backend sdpa|fa2|fa3`。
训练和 BPB 验证共用这个后端，启动日志和续训契约记录实际后端。BASE 在选择 FA2 时，
带 KV cache 的生成样例固定用 SDPA。
`--compile-optimizer` 和 `--no-compile-optimizer` 单独控制 Muon 更新编译，省略时沿用模型的
编译开关，启动脚本对应 `NANOCHAT_BASE_COMPILE_OPTIMIZER=0|1`。
`scripts.performance.benchmark_authenticated_base` 也要求显式传 `--attention-backend sdpa|fa2`，
可用 `--prefetch-depth 0` 建立同步取数基线。

对照相同数据、种子和更新 token 数，使用训练开始输出确认 attention 后端。按实际编译预热
调整 `--min-step`，比较两个 profile 的稳态吞吐和数据等待，并查看整次运行的峰值显存。

```bash
python -m scripts.diagnostics.profile_report --min-step 20 "$eager_jsonl" "$optimized_jsonl"
```

[打包、Liger 和编译对照实测](reports/performance/a800-4090-training-followup.md)

分词器 Rust ingestion 提供
`--native-buffer-size` A/B 开关；本地样本上 8192 比 2048 慢约 9.5%，所以默认
保持 2048，不把减少 Python/Rust 交接次数直接当成吞吐收益。快速 200 步策略
每 100 步保存一次并跳过 step 0 验证。`tok_train` 和训练入口会分别输出清洗、Parquet、
分词器、验证、checkpoint 与 BASE 阶段耗时，便于区分训练计算和流水线 I/O。

depth-scaled init、滑窗、MoE、MLA、扩词表和 tied embeddings 都是需重训或重新
标定的实验变量，不作为默认“高级优化”叠加。已失效的 MTP、层级压缩注意力、
attention registers 和 `qk_scale` 不再作为核心配置或训练入口开关保留。

correctness 报告会对同一 prompt、seed 和贪心解码结果比较 `completion_sha256`，并明确标记计时不是性能证据。除非后续立项融合量化内核，否则不依据 reference-dequantize 的速度继续做性能优化。

当前仓库不提供完整的 checkpoint 转换和打包入口；`chat_cli` / `serve_http` 使用标准模型 checkpoint。

### 6. 推理与评测

CORE 基准数据不随源码分发；运行默认 `base_eval` 或两个完整运行脚本前，需将冻结的 `core.yaml`、`eval_meta_data.csv` 和 `eval_data/` 放到 `$NANOCHAT_BASE_DIR/eval_bundle/`。报告输出仍写到外部数据目录，并默认拒绝覆盖已有结果。

```bash
python -m chat.chat_cli --help
python -m chat.serve_http --help
python -m scripts.evaluation.base_eval --help
python -m scripts.evaluation.chat_eval --help
python -m scripts.evaluation.runtime_bench --help
python -m scripts.evaluation.p0_manifest --help
python -m scripts.evaluation.p0_manifest freeze --help
python -m scripts.evaluation.p0_manifest verify --help
```

官方 IFEval scorer 不做近似替代。它来自 Google Research 单仓库，不能作为普通
PyPI 包声明；评测环境使用下面的固定提交和项目 `eval` extra。第三方源码必须放在
外部数据目录，不能复制进本仓库：

```bash
git clone --filter=blob:none --no-checkout \
  https://github.com/google-research/google-research.git \
  /mnt/d/data/chat/vendor/google-research
git -C /mnt/d/data/chat/vendor/google-research sparse-checkout set instruction_following_eval
git -C /mnt/d/data/chat/vendor/google-research checkout \
  8dadc6c56e2c2e51a9dd7e0d4bf2840922b4b6c0
uv sync --extra gpu --extra eval
export PYTHONPATH=/mnt/d/data/chat/vendor/google-research:/mnt/d/Python/chat/nanochat
```

缺少该固定 scorer 时，官方 IFEval 会失败关闭，不能把 smoke verifier 分数写成
official strict accuracy。

`chat_cli` 和 `serve_http` 的 `--logits-softcap` 都只作用于解码阶段，默认值为 `0`（禁用），有效范围为 `[0, 1000]`。HTTP `/chat` 与 `/v1/chat/completions` 请求体中的 `logits_softcap` 使用同一范围；它不会修改 checkpoint、训练配置或恢复契约。

普通 `chat_eval` 默认运行 ARC、MMLU、C-Eval、C-Eval-Hard、CMMLU。HumanEval 和 MBPP 需要独立隔离的代码评测运行器，当前不可用；不输出缺少这些任务的完整历史 ChatCORE 或大学门禁分数。用 `python -m scripts.evaluation.p0_manifest freeze` 从实际评测文件生成 P0 清单。正式 P0 验收需加 `--require-p0-coverage`，并在运行前用 `python -m scripts.evaluation.p0_manifest verify` 复核文件哈希。

多候选 rerank 默认使用可部署的 majority consensus。报告把实际选择分数、
oracle verifier upper bound 与 PRM 分数放在不同字段；`verifier`/`hybrid`
模式仍是显式 oracle 研究选项，不能作为线上收益。

#### Self-Consistency Inference

自一致性是可选的推理时优化。同一模型对同一个会话上下文独立采样，再按最终答案投票。CoT 可以为每个样本提供推理过程，自一致性负责在多个样本中选出一个。OpenAI `n` 返回多个独立候选，自一致性返回第一条属于获胜组的完整回答。启用该功能只需现有 checkpoint，模型权重保持原样。

投票先取最后一个有效的 `<answer>`，其次识别行首的 `最终答案：`、`答案：`、`Final Answer:` 或 `Answer:`，最后使用整条回答。归一化采用 Unicode NFC 和统一换行，保留数学符号、单位、大小写与代码内部格式。空答案和截断样本计入总样本数，并从有效票中排除。最高票并列时选最早出现的答案组。`agreement_rate` 等于获胜票数除以请求样本数，达到阈值时标记 `consensus=true`。一致率衡量样本之间的支持程度，实际正确率需用独立留出集验证。

```bash
python -m chat.chat_cli --source sft --self-consistency \
  --self-consistency-samples 5 --self-consistency-min-agreement 0.6 \
  --temperature 0.7 --seed 42 --prompt '计算 15 × 12，请用 <answer> 标记最终答案。'
```

```bash
curl http://localhost:8000/chat -H 'Content-Type: application/json' \
  -d '{"prompt":"计算 15 × 12","self_consistency":true}'

curl http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"计算 15 × 12"}],"self_consistency":true,"self_consistency_samples":5,"self_consistency_min_agreement":0.6}'
```

开启后默认生成 5 个样本，范围为 2–8，温度默认 `0.7` 且必须大于 0，种子默认 `42`。HTTP 额外返回 `answer` 和 `self_consistency` 统计。低一致率依然返回获胜回答。全部无效时 `answer=null`，`/chat` 的 `response=null` 且不写入对话，OpenAI 接口的 `choices=[]`。OpenAI 的 completion usage 包含全部候选实际生成的 token，包括实际采样到的结束符。当前组合要求 `stream=false`、`n=1`，与 `response_format` 或 CLI `--tools` 同时使用会报错。

常规引擎共享一次 Prompt Prefill，按候选分配解码 KV Cache。连续批处理引擎使用现有的请求调度和前缀缓存。提高样本数会增加总解码量、显存占用和等待时间。完整投票结束后才返回。数学和答案形式稳定的可验证问答更适合投票，自由文本的同义表述可能进入不同组。可使用本地 GSM8K 官方 test split 做配对对照，分别报告正确率、有效率、平均一致率、平均生成 token 与耗时。

```bash
python -m scripts.evaluation.self_consistency_eval --source sft \
  --model-tag YOUR_TAG --device-type cuda --limit 32
```

## 运行入口

- `tasks.runtime_bench`：在真实 checkpoint/硬件上比较 compute KV 的 batch/backend 性能。报告默认写入 `/mnt/d/data/chat/benchmarks`。
- `configs/*.example.json`：中文优先 SFT 数据混合、基线对照、最多两个架构候选的 shortlist，以及 P0 清单 schema 示例；业务配置复制到 `/mnt/d/data/chat` 使用。P0 实际清单应由 `tasks.p0_manifest_cli freeze` 生成，不能把空示例直接用于评测。

仓库内置回归位于 `tests/`。从仓库根目录安装锁定依赖后运行，测试语料与 checkpoint 均由测试在临时目录生成。

```bash
uv sync --locked --extra cpu --extra dev --extra eval
uv run --no-sync python -m pytest -q tests -m "not (gpu or network)"
uv run --no-sync python -m pytest -q tests -m unit
uv run --no-sync python -m pytest -q tests -m integration
uv run --no-sync python -m pytest -q tests -m system
uv run --no-sync ruff check --select E9,F63,F7,F82

# 在实际 CUDA 环境运行；没有任何通过的 CUDA 测试会使门禁失败
uv sync --locked --extra gpu --extra dev --extra eval
uv run --no-sync python -m pytest -q tests -m gpu --require-gpu -rs
```

用 `--junitxml=reports/cpu.xml --gate-report=reports/cpu.json` 输出逐用例结果、提交号和运行环境。
GitHub Actions 在 PR 上运行离线基础门禁，夜间加入系统用例。CUDA 门禁通过 `workflow_dispatch`
的 `run_gpu` 选项派到已配置的自托管 CUDA runner。未执行的 CUDA 门禁和不可用的原生 Attention
分别通过工作流摘要和 pytest 跳过原因标出。

恢复测试使用通过完整审计的微型语料，对照连续训练和同一 LR 计划下的中断续训。
CUDA 门禁覆盖 BASE、MID、SFT 的 FP16 RNG、GradScaler、模型权重和优化器状态。
DPO、RM、PRM、RL 的精度入口使用 BF16 或 FP32。

PRM 长跑用 `--save-every N` 保存可续训的编号 checkpoint，通过 `--resume-from PATH` 接续。`--resume` 从 `--output` 路径加载。续训沿用原始模型、分词器、训练数据和总步数。早期仅含权重的 PRM checkpoint 仍可用于推理。

PRM 验证报告把等宽分箱 ECE 和 Brier 分数放在校准字段下。排序字段记录
Average Precision（阶梯积分，按相同概率合并阈值）、Precision 和 Recall。
Precision/Recall 默认用 0.5；空样本、分母为零或要求双类的指标缺少类别时，
相应指标输出 `null`。校准计算保留软标签，排序使用 0.5 划分目标类别。

所有入口都可以先执行 `python -m <模块> --help` 做参数级检查。真正的训练、量化和部署验收仍需要对应的数据、已通过门禁的分词器、模型 checkpoint 与目标硬件。
