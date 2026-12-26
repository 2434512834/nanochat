# BASE 数据隔离

| 数据集合 | 用途 | 梯度更新 |
| --- | --- | --- |
| Train | 模型训练 | 是 |
| Val | 验证 Loss、BPB 和模型选择 | 否 |
| Test | 最终泛化评估 | 否 |

原生 BASE 在创建 loader、启动预取和执行优化前对所有选中的数据目录进行一次联合扫描。分布式启动由 Rank 0 扫描，每个 Rank 验证本地文件与扫描结果一致。现有启动脚本可继续传入 `--reject-cross-split-duplicates`，隔离检查默认启用。旧的平铺 Parquet 目录继续按文件名排序，最后一个分片作为 Val。只提供 Train 和 Val 时，报告中 Test 的 `present` 为 `false`。

扫描按原文、Unicode NFKC、NFKC 后去掉首尾空白并把连续空白压缩成一个普通空格的顺序比较 SHA256。报告中的 `exact`、`nfkc` 和 `whitespace` 是互斥计数，一条跨集合重复记录按最先命中的规则统计一次。空文本、空白文本、无效 UTF-8 文本和 NUL 字符行使门禁失败。语义相似度属于单独的质量评估。

扫描以批次读取 Parquet，使用临时 SQLite 索引保存 Val 和 Test 文档指纹。它把 Train 逐批与索引比较。文件 SHA256 在扫描前后各检查一次，原生 Val 另保留已有的 BPB 评估指纹。Manifest 缺失时仍运行完整扫描。独立报告写入 `NANOCHAT_BASE_DIR/data_quality/<model-tag>/split-isolation-*.json`，包含各集合的文档数、字符数和分片摘要，拒绝数量、SHA256、检查时间，以及重复样例的两侧分片和从零开始的行号。扫描遇到读取错误或文件变化时，报告的 `complete` 为 `false`。

`scripts.base_train --qwen` 对 LCCC JSON 使用同一套扫描器，检查 Qwen 实际送入 tokenizer 的对话文本。报告写入 `<output>/data_quality/`。存在 `LCCC-base_test.json` 时，一并检查它与 Train、Val 的隔离。

显式启用 `--continual-config` 时，replay 的训练和验证文件会与主 Parquet 语料共同扫描。Checkpoint 同时绑定 replay 配置和文件字节。原有 BPB 指纹仍然对应实际计算 BPB 的 Parquet Val。

新 checkpoint 的 `training_data_identity` 绑定 Train、Val、可用的 Test、Manifest 和规范化版本。续训必须重新扫描并匹配该记录。缺少数据身份的历史 checkpoint 会被拒绝用于精确续训。既有权重仍可按原有方式用于推理。当前没有迁移流程为历史 checkpoint 补充训练语料证明。
