# 简化记录

按修改过的非空 Python 文件去重，共 30 个模块，其中 24 个为业务或实验模块，6 个为测试。行数按独立补丁的 Git numstat 统计，包含替换、空行和注释。新增与删除分别列出，未把净减少行数当作运行效率指标。

| 路径 | 新增 / 删除 | 简化内容 |
|---|---:|---|
| `eval/base_eval.py` | 0 / 1 | 去除未引用的 torch 名称，保留 torch.distributed。 |
| `eval/core_eval.py` | 11 / 18 | 三种题型共用渲染上下文。 |
| `eval/infer_bench.py` | 1 / 8 | 复用版本检测。 |
| `eval/precision_compare.py` | 2 / 7 | 复用 FP8 筛选，保留实际转换数量和无可转换层报错。 |
| `experiments/arithmetic/addition_small_sample_experiment.py` | 0 / 1 | 移除 json 导入。 |
| `experiments/tool_call.py` | 1 / 1 | 去除未使用的 task，保留其他实验导入的 action。 |
| `nanochat/attention/csa2.py` | 0 / 1 | 移除 forward 内未读取的 d。构造函数的 d 仍用来建立投影。 |
| `nanochat/attention/gdn.py` | 2 / 1 | 分组值路径直接计算专用衰减，避免先计算随即覆盖的普通 softplus。两条分支原有公式保持不变。 |
| `nanochat/attention_report.py` | 2 / 2 | 将版本读取作为公共函数。 |
| `nanochat/common.py` | 13 / 0 | 统一反缩放和各设备溢出标志归约。 |
| `nanochat/gpu_profiles/fp8.py` | 3 / 2 | 明确公开 BASE 层筛选函数。所有仓库内调用已迁移。 |
| `nanochat/reasoning/arithmetic.py` | 1 / 1 | 去除 neg，保留四则运算和精确整除校验。 |
| `nanochat/run_identity.py` | 17 / 0 | 集中主进程日志写入及失败广播。 |
| `nanochat/stage_objectives.py` | 0 / 1 | 删除独立 torch 导入，保留 functional 和全部目标公式。 |
| `nanochat/training_routes/metric_reduction.py` | 10 / 1 | 共用 FP64 最大值归约，保留整数求和。 |
| `scripts/base_train.py` | 33 / 60 | 合并日志、计时、两次 RNG 采集实现、溢出判断与更新区间。 |
| `scripts/chat_rl.py` | 3 / 11 | 复用写入与异常传播。 |
| `scripts/chat_sft.py` | 14 / 26 | 合并计时、溢出判断和更新区间。 |
| `scripts/chat_sft_core.py` | 12 / 28 | 复用日志写入和恢复布局。保留 record_sft_event 调用签名。 |
| `scripts/dialogue_zh.py` | 0 / 1 | 删除 hashlib 导入。 |
| `scripts/fp8_numerics.py` | 2 / 5 | 形状清单直接使用 BASE 策略。 |
| `scripts/fp8_preflight.py` | 2 / 2 | 预检使用公共函数名。 |
| `scripts/optimization_preflight_worker.py` | 2 / 7 | 删除内嵌 FP8 筛选及不再使用的 nn 名称。 |
| `scripts/post_train.py` | 0 / 1 | 删除未引用的 functional 别名。 |
| `tests/test_chat_rl_checkpoint.py`、`tests/test_chat_rl_entry_smoke.py` | 0 / 2 | 各移除一个 Path 导入。 |
| `tests/test_strict_evaluation.py` | 0 / 1 | 删除未用 json 名称。 |
| `tests/test_expert_upgrade.py` | 14 / 11 | 为手动构造的 Gloo 组提供 CPU 设备。先计算完整模型参考值，再比较分片梯度和更新，消除依赖循环先后赋值的隐式状态。 |
| `tests/test_fp8_numerics.py` | 11 / 0 | 新增 6 个维度下界和对齐用例。 |
| `tests/test_training_stability.py` | 31 / 0 | 新增双进程单 Rank 溢出、同步降尺度、重试解缩放及 FP64 归约测试。 |

业务与实验代码合计 +131 / −186，净减 55 行。测试代码 +56 / −14，净增 42 行。Python 合计 +187 / −200，净减 13 行。另有依赖声明与锁文件 −12 行。空包不占行数。没有减少历史断言或放宽阈值。

各入口合并前后的顺序和约束见 [MERGED_CODE.md](MERGED_CODE.md)。用户工作区同时发生的 GDN 参考门控形状修复、Muon 衰减和恢复策略、数据准入、启动器、生成及评测更改均未计入此表。
