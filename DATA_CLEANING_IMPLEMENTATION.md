# 数据清洗实现与用法

本次将 YAML 配置入口接入已有质量审计：`python -m data.cli clean --config configs/data/clean.example.yaml --profile base --output-dir /tmp/nanochat-clean-v1`。示例输入文件已包含在 `configs/data/examples/`。`--dry-run` 只扫描并打印报告；`--audit-only` 发布审计报告而不生成训练视图。默认 profile 使用配置顶层 `options`，`--profile` 将指定 profile 的选项覆盖其上。

调用链：CLI 使用 `data.corpus_config.load_corpus_config` 严格解析 YAML，按配置文件目录解析相对源路径和输出路径，再调用唯一的 `nanochat.training_ops.quality.audit_sources` 核心。该核心流式读取输入，先登记 held-out 数据，使用 SQLite 索引检查重复与跨分区身份，生成 findings、train accepted/quarantine 与 Manifest，并在新目录原子发布。原始文件不改写，已有输出目录拒绝覆盖。当前输出策略沿用 `report_only`、`quarantine`、`filter`；不新增独立规则实现。

退出码：0 表示审计结果 `READY` 或 `READY_WITH_WARNINGS`，2 表示 `BLOCKED`，1 表示配置、输入或发布错误。`BLOCKED` 时可能已有审计产物，使用训练视图前仍需检查 Manifest 状态。现有 `scripts.training_quality` 入口保持可用。

当前 CLI 未实现断点恢复、多进程并行、人工复核重放或清洗产物独立校验命令。语义评分仍未打通；`unscored` 维度不计为满分。
