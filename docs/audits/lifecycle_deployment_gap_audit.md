# 训练生命周期和部署差距审计

本地实施基线为 `15d6e4b`，其父提交为 `a09a2ce`。验收使用单台 RTX 5060 Ti，训练数据使用云机现有 LCCC-base 派生切片。

| 能力 | 状态 | 路径及证据 |
| --- | --- | --- |
| 单机阶段编排 | PASS | [配置](../../nanochat/pipeline/config.py)、[执行器](../../nanochat/pipeline/executor.py)和[状态库](../../nanochat/pipeline/state.py)组成带文件制品边的 DAG。云端完成 tokenizer 导入、BASE、SFT、导出和独立验证。 |
| SQLite 日志与阶段复用 | PASS | 已完成运行执行 `resume` 返回 0，日志仍各一份。自动化测试覆盖真实子进程、并发执行器租约以及已提交输出被改动时拒绝复用。 |
| BASE 原生恢复 | PASS | 单卡在第 1 步提交后取消，通过 `--resume-latest` 恢复到第 12 步。恢复版和连续训练版最终 23 个权重张量逐一相等。Tokenizer 阶段未重跑。 |
| 训练数据 | PARTIAL | BASE 消费 `round5-base/corpus` 及既有 P0 审计。SFT 使用独立的 LCCC 派生问答切分和 SFT 审计。数据均为小样本，当前切片缺用于正式规模矩阵的冻结目录清单。 |
| 原生部署包 | PASS | [部署入口](../../scripts/checkpoint/native_package.py)复制原生 checkpoint 和 tokenizer，绑定文件摘要。CPU 与 CUDA 新进程校验均通过，并复用 [数值探针](../../chat/deployment_probe.py) 执行 Prefill 和缓存 Decode。篡改副本的 tokenizer 文件后检查拒绝加载。 |
| HTTP 候选验收 | PASS | 复用 [HTTP 服务](../../chat/serve_http.py)。CUDA 上 `/health` 与包的模型及 tokenizer 身份一致，实际生成返回 4 个 Token。验收实例只绑定云机回环地址，结束后停止。 |
| 晋升与回滚 | PARTIAL | 用 [已有发布 CLI](../../scripts/self_improvement/experiments.py) 在独立 SQLite 库验证比较、晋升及 CAS 回滚。两模型均为 0 分，零退化门槛仅用于流程验收。严格提升门槛拒绝候选。生产流量切换仍需运维集成。 |
| 完整阶段和模型门禁 | UNVERIFIED | MID、DPO、RM、PRM、RLVR 和蒸馏映射到现有入口。各自的真实数据、恢复、指标与端到端合同需分别验收。行为样例不覆盖生产安全和通用能力。 |
| 量化与部署运维 | PARTIAL | 现有 INT8 回归复用同一数值探针。统一的 INT8 HTTP 装载、服务托管、自动流量回滚和生产监控仍待实现。 |

运行方式见[操作说明](../pipeline/PIPELINE_OPERATIONS.md)。本轮独立云机验收目录为 `/hy-tmp/nanochat-lifecycle.lkylJ22b/`。主运行 `runs/lccc-final` 包含 SQLite、分阶段日志、临时 checkpoint、部署包及验证报告。目录下另有 HTTP、量化测试及临时发布验收日志。测试共通过 10 项，含编排与既有量化部署回归。
