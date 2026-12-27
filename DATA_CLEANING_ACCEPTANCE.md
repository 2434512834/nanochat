# Phase-02 清洗验收

最终状态：**BLOCKED**（Phase-02 未完成；按用户三态口径为 PARTIAL）。C01–C50 的逐项状态见 `DATA_CLEANING_AUDIT.md`。本次仅将 C46 的 YAML 和统一 CLI 局部接入现有审计核心；其余未完成项不能标记通过。

| 编号 | 功能 | 修改前 | 修改后 | 代码位置 | 测试证据 | 验收状态 |
|---|---|---|---|---|---|---|
| C46 | YAML 清洗入口 | 独立 JSON CLI；数据 CLI 无 clean | `data.cli clean` 可用，含 profile、dry-run、audit-only | `data/cli.py`、`configs/data/clean.example.yaml` | `data/tests/test_clean_cli.py`、真实入口 | 局部通过 |
| C01–C45、C47–C50 | 清洗规则、评分、恢复、并发、报告 | 部分能力分布于已有模块 | 本次未完整补齐 | `nanochat/training_ops/quality*`、`data/parquet/quality.py` 等 | 相关回归通过；专项验收未执行 | 未完成总体验收 |

未新增依赖。未执行性能 A/B、语义误删率标注评估、完整故障注入、训练阶段全矩阵验收。既有工作区修改保留，未提交或推送代码。下一阶段应优先明确训练准入契约、补齐可重放的隔离复核与断点恢复，并以标注集验证语义质量指标。
