# 未清理项目与复核顺序

风险分级依照 [回归规范](docs/regression-audit-policy.md)。下表中待确认项均保留。风险列描述误删或错误合并的影响，不代表已在生产中复现。

| 编号 | 位置与现象 | 分级 | 保留理由与下一项验证 |
|---|---|---|---|
| T1 | `nanochat/rollout/__init__.py` 的 episode 首轮预算分支读 seq | P2 | 合法 CLI 的预算由 `training_routes/policy.py` 限制，耗尽时通常已有上一轮结果。直接传入负预算或无效上限仍需独立定义契约。增加无效首轮输入和合法末轮耗尽测试后再决定如何拒绝。 |
| T2 | `scripts/base_train.py` 直接导入 3 个 FLA 运算，`muon_gdn_ab.py` 动态执行更新函数源码 | P2 | 前者检查可执行符号，后者用 exec 生成带探针的函数。find_spec 或删除 Tensor 名称都不能替代原行为。需独立隔离实验入口，并验证找不到内核时明确报错。 |
| T3 | `scripts/bench_attention_ab.py`、`bench_attention_optimized.py`、`bench_budget_graph_live.py`、`probe_mqa_layout.py` | P2 | 闭包引用随后被释放的图、优化器、输出和静态张量。需先测回放顺序、峰值显存和释放后生命周期，再重写闭包。默认参数捕获可能延长张量寿命。 |
| T4 | `nanochat/gpt.py` 的注意力类、`stage_prefetch.Supervised`、`tokenizer.TOKENIZER_BYTES_FILENAME` | P2 | 仍有测试、SFT 和迁移入口经旧路径取符号。可为旧路径增加显式兼容性测试，再单独讨论公开接口。 |
| T5 | `data/data_auditor/audit.py` 的 RULES、`nanochat/rollout/__init__.py` 的 transition | P3 | 模块级导出可能服务外部使用者。先界定公开调用面。历史 `docs/audit_20261215/probe.py` 中的 os 属于存档，保留原证据。 |
| T6 | `scripts/fp8_numerics.py` 和 `optimization_preflight_worker.py` 的报告写入 | P3 | 两段写入相同，但其他报告的覆盖权限、fsync、编码、唯一临时文件要求不同。独立工作进程不应因共用几行代码而加载另一条 CLI。后续先建立并发发布和异常清理测试。 |
| T7 | 多个 `scripts/qwen4_*.py` 文件摘要、`scripts/sft_admission.py` 和数据质量工具 | P2 | 独立解释器、块大小、缺失文件语义和校验范围不同。合并前用空文件、跨块、文件变化和缺失输入验证字节身份。 |
| T8 | `muon_local_ab.py`、`muon_gdn_ab.py` 数据准备和性能实验的 step | P3 | 历史实验有固定路径、源码插桩与不同评价指标。先明确独立复现实验所需的版本，再抽取数据读取。 |
| T9 | 停止信号、模拟 tokenizer、Engine 采样与缓存测试替身 | P3 | 有重复的最小夹具。共享状态可能导致测试顺序依赖，保留独立夹具。 `test_eval_buckets.py` 异常后的 yield 使函数具有生成器语义，删除会改变故障发生时机。 |
| T10 | `data/data_auditor/tests/test_audit.py` 与 `docs/audit_20261215/test_audit.py` | P3 | 默认导入模式同名冲突，分别执行。全局切换 pytest 导入模式会影响从其他测试文件导入的夹具。 |
| T11 | 数据 requirements 与主项目可选组、psutil、PyYAML、Jinja2 | P3 | 见 [依赖核查](DEPENDENCY_AUDIT.md)。按安装配置逐一验证最小环境，避免把传递依赖误判为稳定的直接依赖。 |
| T12 | `outputs/`、忽略的数据目录、日志、历史 CSV/JSONL 和审计压缩包 | P3 | 部分目录由其他任务持续写入。先确认产物拥有者、保留期、指纹及恢复依赖。本次不做过期推断和删除。 |
| T13 | `data/cli.py` 和 `nanochat/training_generation.py` 正整数转换 | P3 | 各 5 行的解析器一致。数据工具支持独立安装，引入训练包会增加耦合。等两个入口具备同一个轻量依赖时再评估。 |
| T14 | `eval/fixed_scoring.py` 和 `nanochat/reasoning/verifier.py` 拒绝 JSON 重复键 | P3 | 局部钩子相同，外层对输入长度、异常和计分的要求不同。避免让验证器依赖评测入口。若增加共用解析模块，先覆盖嵌套重复键、非有限数和超长输入。 |

## 尚未满足的验证条件

- 单卡可运行 CPU 双 Rank Gloo、CUDA 和局部混合精度用例。仍需真实多卡 NCCL 验证 ZeRO-2 分片、通信次序、单 Rank 出错、RNG 和模型重载。
- 未运行多机容灾、长期训练、全量密封评测、正式质量晋级、生产规模吞吐验收或每种 GPU 配置。小模型逐项相等只覆盖实际测过的输入。
- 未证明仓库外没人导入两个历史空包，或引用此前的私有名称 `_eligible`、`_version`。外部工具可改用 `eligible_linear` 与 `package_version`。
- 主干文件有其他并发修改。清理补丁和验证快照的范围见 [总报告](CLEANUP_REPORT.md)。新的工作区状态须单独核验。
