# BASE 多轮对话统计与清洗

支持本地 JSON、JSONL、JSONL.GZ 和对话 Parquet。Parquet 行需包含 `messages` 或 BELLE 多轮字段。Hugging Face 数据可先导出为 Parquet 或 JSONL。画像入口逐条读取 JSON 数组，清洗入口的 JSON 输入仍限 32 MiB。

```powershell
python -m data.base.profile_base_dialogue --source lccc=raw/lccc.jsonl --source belle=raw/belle.jsonl.gz --output-dir out/profile
python -m data.base.profile_base_dialogue --verify out/profile
python -m data.base.prepare_base_dialogue --input raw/dialogue.jsonl --output-dir out/clean --config data/base/dialogue_config.example.json
python -m data.base.prepare_pretrain_data --train-input out/clean/train.jsonl --val-input out/clean/val.jsonl --output-dir out/parquet
```

画像接受重复的 `--input` 或 `--source 名称=文件`。同名来源的多文件会汇总，文件级计数和指纹仍保留。输出包括 `profile.json`、六份带筛选的 Excel、带原始位置和指纹的 `abnormal_samples.jsonl`，以及可用 `--verify` 检查的 `manifest.json`。JSONL 指纹按原始行字节计算，JSON 数组按原始元素字节计算，Parquet 使用规范化行 JSON 的指纹。跨格式比较可使用规范化对话和消息指纹。

使用 `--tokenizer-dir path/to/tokenizer --sequence-length 2048` 统计真实 Token。可用 `--tokenizer-fingerprint sha256:…` 校验指定身份。报告分别统计原始消息正文和按 BASE 角色标签渲染的文档，超窗率包含训练数据加载器添加的 BOS。渲染统计只覆盖可正常渲染的对话，并单列无法渲染的数量。未提供分词器时，Token 指标显示为 `null`。清洗入口仍使用 `--training-window` 进行复核。

画像的 SQLite 状态位于输出目录旁的 `.<输出目录名>.checkpoint`。中断后用相同输入和配置重跑即可恢复。恢复时会重读文件前缀，已提交的记录只计一次。报告在全部文件写入后整体发布，输出目录必须尚未存在。文件流无法继续读取时，报告标为 `partial`，命令返回非零状态。

`state.sqlite` 的 `record_index` 关联每条记录的原始行号或记录编号、原始指纹和规范化指纹。`file` 对应 Manifest 输入列表中的零起始索引。语言报告将文字脚本作为可复核的线索，拉丁字母比例涵盖多种语言，共用汉字的简繁状态记为未知。代码、数学、Markdown 和其他内容标签可以重叠。

### 核对 Hugging Face 下载和 split 覆盖率

```powershell
python -m data.acquisition.download_hf_dataset_full --repo-id org/dialogues --revision <commit> --output-dir raw/dialogues --pattern '^data/.*\.parquet$' --check-only --check-json download-check.json
python -m data.base.profile_base_dialogue --download-report download-check.json --download-root raw/dialogues --split 'train=data/train-*.parquet' --split 'validation=data/validation-*.parquet' --output-dir out/profile
```

将示例中的 commit、路径和分片命名替换为实际发布信息。画像记录仓库、固定版本和下载选择条件，复验已校验分片，并在 `profile.json` 的 `splits` 和来源 Excel 中列出读取、缺失、校验失败或读取不完整的分片。覆盖率的分母仅包含下载检查报告中匹配 split 规则的目标。检查时使用了索引或文件数限制，覆盖率也只代表该范围。下载报告没有上游样本总数时，样本覆盖率为 `null`。缺分片时仍生成可核查的 `partial` 报告。

全局、来源及已声明的 split 都有长度分桶。区间左闭右开，例如 `[512, 1024)`。文本质量表还按消息的空白、数字、Unicode 标点和重复行字符占比，以 10 个百分点分桶，每桶同时列消息数、字符数和 Token 数。空消息的比例记为未定义，重复行字符只累计同一消息内第二次及以后出现的相同非空行。

输入中的消息角色、正文及代码布局用于清洗和去重。OpenCC 和文字脚本提供语言线索，共用汉字以及只有汉字的日文无法可靠区分。语言门禁跳过常见 Markdown 代码区域，保留技术术语。个人信息匹配由现有安全扫描器处理，命中样本的拒绝记录只含来源、指纹及原因。

离线语义审核可用 `--semantic-audit verdicts.jsonl` 导入。每行格式如下，`dialogue_id` 使用已清洗样本中的 ID。各检查取值为 `pass`、`flag`、`uncertain`，后两者列入 `review.jsonl`。审核记录通过来源和 ID 回查。判定由外部离线模型或人工提供。

```json
{"dialogue_id":"sha256:已清洗样本的指纹","checks":{"coherence":"pass","relevance":"uncertain","entity_consistency":"flag"}}
```

## 报告示例

以下是示意片段，未使用真实语料运行。

清洗前的 `profile.json` 包括全局 `dataset`、逐来源 `sources` 和全局 `duplication`。下例节选了记录、对话和消息计数，以及混合文字脚本的比例。

```json
{"dataset":{"counts":{"records":4,"dialogues":4,"messages":16},"message_language_distribution":{"han_latin_mixed":{"count":11,"ratio":0.6875}},"dialogue_rendered_tokens":null}}
```

清洗后的 `cleaning_report.json` 示例。

```json
{"schema":"nanochat.base_dialogue.v3","counts":{"input":4,"train":1,"val":1,"normalized_duplicate":1,"personal_information":1}}
```

目录还包含前后对照的 `language_distribution.json`、`quality_distribution.json`、`duplicate_report.json` 和 `split_leakage_report.json`。划分检查覆盖完全重复、规范化重复和首问分组。近似聚类、语义模型验收和性能基准仍需单独完成。
