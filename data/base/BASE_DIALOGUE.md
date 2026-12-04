# BASE 多轮对话统计与清洗

支持本地 JSON、JSONL、JSONL.GZ 和 Parquet。Hugging Face 数据可先导出为 Parquet 或 JSONL。JSON 数组输入限 32 MiB，大文件使用流式格式。

```powershell
python -m data.base.dialogue_profile --input raw/dialogue.jsonl --output-dir out/profile
python -m data.base.prepare_base_dialogue --input raw/dialogue.jsonl --output-dir out/clean --config data/base/dialogue_config.example.json
python -m data.base.prepare_pretrain_data --train-input out/clean/train.jsonl --val-input out/clean/val.jsonl --output-dir out/parquet
```

两条统计和清洗命令都可传入 `--tokenizer-dir` 读取实际 NanoChat 分词器，再用 `--training-window` 统计超窗长度。清洗时将超窗样本列入复核，保留完整对话。未提供分词器时报告将 token 统计写为 `null`。

输入中的消息角色、正文及代码布局用于清洗和去重。OpenCC 和文字脚本提供语言线索，共用汉字以及只有汉字的日文无法可靠区分。语言门禁跳过常见 Markdown 代码区域，保留技术术语。个人信息匹配由现有安全扫描器处理，命中样本的拒绝记录只含来源、指纹及原因。

离线语义审核可用 `--semantic-audit verdicts.jsonl` 导入。每行格式如下，`dialogue_id` 使用已清洗样本中的 ID。各检查取值为 `pass`、`flag`、`uncertain`，后两者列入 `review.jsonl`。审核记录通过来源和 ID 回查。判定由外部离线模型或人工提供。

```json
{"dialogue_id":"sha256:已清洗样本的指纹","checks":{"coherence":"pass","relevance":"uncertain","entity_consistency":"flag"}}
```

## 报告示例

以下是示意片段，未使用真实语料运行。

清洗前的 `profile.json` 逐源报告包括角色、语言线索、字符和质量统计。

```json
{"sources":[{"source":"raw/dialogue.jsonl","counts":{"dialogues":4,"messages":16},"language_messages":{"han_with_latin":11,"shared_han":5},"dialogue_tokens":null}]}
```

清洗后的 `cleaning_report.json` 示例。

```json
{"schema":"nanochat.base_dialogue.v3","counts":{"input":4,"train":1,"val":1,"normalized_duplicate":1,"personal_information":1}}
```

目录还包含前后对照的 `language_distribution.json`、`quality_distribution.json`、`duplicate_report.json` 和 `split_leakage_report.json`。划分检查覆盖完全重复、规范化重复和首问分组。近似聚类、语义模型验收和性能基准仍需单独完成。
