# 数据隔离与训练准入

## 数据身份和分区

`source-scoped-lineage-v1` 统一处理文档、派生样本、会话和问题族。局部 ID 优先使用 `source_namespace`，然后使用 `dataset_id` 或 `source_id`。已有的全局 SHA-256 ID 保持原值。转换程序保留来源版本、原始行位置、原始内容和身份依据。缺少原始会话 ID 时，使用独立标记的内容派生会话身份，并在覆盖报告中单独计数。

审计保护顺序为 Test、Validation、Train。训练只能使用 Train，验证和选型只能使用 Validation 或 Dev。历史训练、Tokenizer、Teacher、Reference、Reward 和 Replay 要与当前保留集双向校验。同一份合格 Train 可以在多个阶段复用。

## 独立审计和运行时检查

| 检查 | 方法 |
| --- | --- |
| 精确重复 | 原始 SHA-256、Unicode NFKC、空白归一化，以及按语料选择的 casefold |
| 来源关联 | 带命名空间的文档、样本、会话、家族、父样本和语义簇身份 |
| 近似重复 | 字符 5-gram Jaccard，默认阈值 0.85。确定性前缀索引枚举候选，再计算精确相似度 |
| 片段污染 | 连续 24 字符窗口和 13 词窗口。短文本仍参与精确和身份检查 |
| 运行时绑定 | Manifest、分片和依赖报告的 SHA-256。恢复时重验数据、Tokenizer 和 checkpoint 谱系 |

独立审计生成 `split_isolation_report.json` 和封存 Test 的哈希签名。严格训练只需读取 Test 的文件校验值及哈希签名。候选待复核时返回 `NEEDS_REVIEW`，扫描受限或输入变化时返回 `INCOMPLETE`，仅核对字节时返回 `NOT_VERIFIED`。严格准入只接受完整、无未决候选的 `PASS`。

MinHash 使用固定种子 42、112 个哈希、14 个 bucket，每组 8 个哈希。验收脚本用它与确定性 Jaccard 结果对照。正式准入使用全量确定性检查。参考资料 [FineWeb](https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1)、[DataTrove MinHash](https://github.com/huggingface/datatrove/blob/main/examples/minhash_deduplication.py)、[EleutherAI 数据污染检测](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/decontamination.md)。

## 入口

- `scripts.tok_train` 绑定 Train 分片、实际采样流、采样策略和词表。用 `--verify-sampled-stream` 重放采样。严格 BASE 拒绝缺少训练来源证明的 Tokenizer。
- BASE 和本地 Parquet SFT 使用 `--strict-data-isolation --data-isolation-report PATH`。启用严格 SFT 时使用 `--sft-test-tokens=0`。封存评估由独立进程加载预先冻结的 checkpoint。
- 原生 CPT、Distill、DPO、RLVR、Reward 和 Indexer 在严格模式校验 checkpoint 谱系，并核对当前训练和验证数据。独立入口与正式阶段复用相同的身份和角色检查。旧版 `chat_rl` 的内置 GSM8K 采样没有完整来源绑定，严格 RL 使用原生 `scripts.rlvr`。
- `formal-window-v2` 使用 `operations.data_quality.isolation_reports` 中选定阶段的 `base` 或 `sft` 报告。报告对应 `data_root/base` 或 `data_root/dialogue` 的原始合格分片。Parquet SFT 保留 `text` 和 `turns`。已有本地 SFT 混合配方可在兼容窗口使用，其训练来源需要独立绑定才能进入严格窗口。

独立近似和片段证明覆盖报告内的分片。其他阶段额外引入的 JSONL 由入口核验字节、已知数据暴露、精确文本及结构身份。额外 JSONL 的全量近似和片段覆盖需要把这些数据纳入独立审计。

## WSL2 复现

使用 `python -m scripts.prepare_lccc_isolation --archive ARCHIVE --output DATASET` 准备语料，
再用 `python -m nanochat.lifecycle_isolation --dataset DATASET --output ADMISSION --casefold` 验证。
Tokenizer、BASE、CPT 和 SFT 分别调用 `scripts.tok_train`、`scripts.base_train`、
`scripts.cpt_train` 和 `scripts.chat_sft`。冻结证据检查见
`python -m scripts.data_isolation_evidence --help`。
