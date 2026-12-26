# 未清理项目与复核顺序

风险分级依照 [回归规范](../regression-audit-policy.md)。下表中待确认项均保留。风险列描述误删或错误合并的影响，不代表已在生产中复现。

| 编号 | 位置与现象 | 分级 | 保留理由与下一项验证 |
|---|---|---|---|
| T1 | `nanochat/rollout/__init__.py` 的 episode 预算 | 已处理 | 空回复立即报错，预算耗尽判断在构造 `seq` 和检查终止动作之后。见 `tests/test_rollout_budget_contract.py`。 |
| T2 | scripts/base_train.py 的三个 FLA 导入 | P2 | 保留可执行符号检查。失效的源码插桩已移除，见 [清理记录](../final_cleanup/deleted_code.md)。 |
| T3 | `scripts/bench_attention_ab.py`、`bench_attention_optimized.py`、`bench_budget_graph_live.py`、`probe_mqa_layout.py` | P2 | 闭包引用随后被释放的图、优化器、输出和静态张量。需先测回放顺序、峰值显存和释放后生命周期，再重写闭包。默认参数捕获可能延长张量寿命。 |
| T4 | `nanochat/gpt.py` 的注意力类、`stage_prefetch.Supervised`、`tokenizer.TOKENIZER_BYTES_FILENAME` | P2 | 仍有测试、SFT 和迁移入口经旧路径取符号。可为旧路径增加显式兼容性测试，再单独讨论公开接口。 |
| T5 | `nanochat/rollout/__init__.py` 的 transition | P3 | 保留模块级兼容导出和历史审计脚本。数据审计器的规则集合由 `rules/registry.py` 管理。 |
| T6 | FP8 数值检查和优化预检的报告写入 | 已处理 | 两个入口均调用 `scripts.probe_report.write_report`。 |
| T7 | 文件摘要 | P2 | Ampere、中文分词器基准和 QSA 训练审计共用 `data.parquet.quality.sha256_file`。独立运行、8 MiB 分块、缺失返回空值或组合指纹的入口仍分别保留。 |
| T8 | 历史 Muon 脚本 | 已处理 | 保留原始数据。新验证使用 scripts.muon_pair 和 scripts.muon_d32_audit。 |
| T9 | 停止信号、模拟 tokenizer、Engine 采样与缓存测试替身 | P3 | 有重复的最小夹具。共享状态可能导致测试顺序依赖，保留独立夹具。 `test_eval_buckets.py` 异常后的 yield 使函数具有生成器语义，删除会改变故障发生时机。 |
| T10 | 两个 `test_audit.py` 的导入名 | P3 | 本地 `data/data_auditor/tests/__init__.py` 可区分包名。干净检出仍需确认该标记已纳入版本管理。 |
| T11 | 数据 requirements 与主项目可选组、psutil、PyYAML、Jinja2 | P3 | 见 [依赖核查](../审计/DEPENDENCY_AUDIT.md)。按安装配置逐一验证最小环境，避免把传递依赖误判为稳定的直接依赖。 |
| T12 | 本地实验产物和备份 | P3 | 生成的权重、数据、日志等按根目录 `.gitignore` 过滤。复现脚本和补丁仍可见。清理历史实验前需核对保留期、指纹及恢复依赖。 |
| T13 | 数据与训练 CLI 的正整数转换 | 已处理 | 共用 `nanochat.validation.positive_int`。 |
| T14 | 评测与推理验证器拒绝 JSON 重复键 | 已处理 | 共用 `nanochat.validation.unique_keys`，各入口保留原有异常处理。 |

## 尚未满足的验证条件

- 单卡可运行 CPU 双 Rank Gloo、CUDA 和局部混合精度用例。仍需真实多卡 NCCL 验证 ZeRO-2 分片、通信次序、单 Rank 出错、RNG 和模型重载。
- 未运行多机容灾、长期训练、全量密封评测、正式质量晋级、生产规模吞吐验收或每种 GPU 配置。小模型逐项相等只覆盖实际测过的输入。
- 未证明仓库外没人导入两个历史空包，或引用此前的私有名称 `_eligible`、`_version`。外部工具可改用 `eligible_linear` 与 `package_version`。
- 主干文件有其他并发修改。清理补丁和验证快照的范围见 [总报告](../变更记录/CLEANUP_REPORT.md)。新的工作区状态须单独核验。
