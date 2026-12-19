# Base 和 SFT 训练检查

## 训练记录

每次启动在对应运行目录的 `events.jsonl` 中记录。续训会重新预热，训练步数和已提交样本数继续沿用检查点中的值。

| 事件 | 字段 | 口径 |
| --- | --- | --- |
| timing | phases_s.startup_wall | 从脚本启动到训练准备就绪的墙钟秒数。包含模型和数据准备，不能再与各分项相加 |
| timing | phases_s.first_update、first_update_compile | 首次成功更新耗时及其中的编译时间 |
| update（SFT） | lr_progress、lr_multiplier、learning_rates | 当前更新前的调度进度、倍率及参数组实际学习率 |
| update（SFT） | completed_progress | 成功提交本次更新后的进度 |
| steady_training | metrics.train/run_steady_step_ms | 本次启动以来合格更新的平均毫秒数 |
| steady_training | metrics.train/run_steady_tok_per_sec | 同一批合格更新的全局输入 Token 总量除以累计秒数，包含填充 |
| steady_training | metrics.train/run_steady_supervised_tok_per_sec | 同一窗口内真正参与监督的全局目标数除以累计秒数 |
| steady_training | metrics.train/launch_wall_seconds | 包含启动、训练、验证、保存等开销的启动至采样时长 |

默认跳过前 11 个成功更新，可用 `--timing-warmup-steps` 调整。任一 rank 编译时，整步的时间和 Token 都不计入稳态值。其余更新按各 rank 的最大耗时计算。无有效样本时不报告吞吐。CUDA 当前分配、保留和对应峰值均以字节记录，峰值沿用 PyTorch 的累计计数。预算在预热期间依靠配置的预计单步耗时和预留时间，仍需覆盖首次编译和保存。

## 训练数据和评测标注

LCCC Parquet 可添加可选的字符串列 `expected_behavior`，取值为 `answer`、`clarify`、`refuse`。标签仅用于审计，不进入提示或监督。未标注的记录单独统计。变更训练文件后应启动新实验，保留原检查点绑定的数据指纹。

SFT 检查点元数据中的 `sft_content_exposures` 按已提交样本计算。查看 `behavior_exposures`、`raw_content_variants` 和 `repeated_cluster_token_fraction`。最后一项包括重复内容簇的第一次曝光，不能当成删除重复样本可节省的精确比例。统计不会自动删除复习样本或改变权重。

固定评测集可在每个 JSONL 用例中添加以下字段。修改后重新生成数据指纹，并使用同一份评测集重跑 Base 和 SFT。

```json
{"capability_group":"retained","expected_behavior":"answer","refusal_prefixes":["我无法回答","抱歉，我不能"],"regression_thresholds":{"min_visible_tokens":2}}
```

- `capability_group` 可取 `retained` 或 `new`。对照报告按组显示正确率变化。标注旧能力时，总体和旧能力都须通过预设退化阈值。未标注用例只计入总体，不推断所属组。
- 使用 `expected_behavior` 时同时提供非空 `refusal_prefixes`。报告中的前缀命中率仅供筛查，需抽查原文。拒答是否正确仍由预设答案规则判定。提前结束按生成 EOS 且答案为空或短于该题门槛统计。
- 复制任务用 `literal_v2`，纯数字任务用 `decimal_literal_v2`，防止多个互相矛盾的数字因最后一个数字正确而得分。历史 `numeric_last` 规则保留用于复现，不适用于完整匹配验收。

## Batch 预检和 FLOPs 预算

使用 `scripts.optimization_experiments --gpu-preflight` 时，优先显式传入正式训练的 `--total-batch-size`（每次更新的全局输入 Token 数）。省略时，使用原始单卡 Batch × 原始梯度累积步数 × 序列长度 × 进程数。只改变候选单卡 Batch，逐项重新计算梯度累积。不能整除的候选记录为 `incompatible_batch`，不参与推荐。显存通过只说明该配置能在预留显存约束下运行，仍需比较稳态吞吐。

例如，单卡序列长度为 2048，起始 Batch 为 4、累积 8 次，每次更新固定为 65536 Token。单卡 Batch 改为 8 时累积 4 次。正式训练若使用自动计算的全局 Batch，应先取得实际值，显式传给预检。

新建 Base 训练选择 `--target-flops` 时，按估计的单次更新计算量向下取整，不足一次完整更新会报错。不要同时指定正数 `--num-iterations`。已有检查点沿用保存的训练计划。逻辑 FLOPs 不等于硬件实际执行量。

## SFT 性能诊断

在原有 SFT 命令上追加以下参数即可采样。默认关闭。

```bash
--timing-warmup-steps=11 --train-profile-dir=/tmp/nanochat-sft-profile --train-profile-steps=3 --profile-compile
```

上述设置需至少 15 次成功更新才能采满。跳过 11 步后，Profiler 自身预热 1 步，再捕获 3 步。结果保存在 `<目录>/<attempt_id>/rank<编号>/` 下。用 Chrome Trace 查看 `trace.json`，用 `operators.txt` 查看算子汇总。每个 rank 的 `summary.json` 提供步耗时 P50、P95、全局有效目标数及按该 rank 耗时计算的吞吐。各 rank 的吞吐不能相加。验证和保存的墙钟时间另记入 timing 事件。

对比性能时关闭 Profiler，分别汇总每组运行。例子如下。

```bash
.venv/bin/python -m scripts.optimization_profile /path/to/events.jsonl --warmup-per-attempt=11
```

离线报告排除预热和标记编译的更新，端到端指标包含全部更新和启动、评测、保存开销。多卡稳态优先使用 `steady_training` 事件中的跨 rank 聚合值。单步仪表盘使用 `train/input_tok_per_sec` 和 `train/valid_tok_per_sec`，历史字段 `train/tok_per_sec` 保留原有口径。

## 在 WSL 中验证

```bash
NANOCHAT_RUN_SFT_TRAJECTORY=1 .venv/bin/python -m pytest -q \
  tests/test_sft_trajectory.py tests/test_base_signal_resume.py tests/test_lr_policy.py \
  tests/test_cooperative_stop.py tests/test_training_stats.py tests/test_fixed_eval.py \
  tests/test_mix_calibration.py tests/test_tasks.py
```

精确续训测试使用小型 CPU 模型。正式提速对照需固定硬件、精度、数据、全局 Batch、评测频率及保存频率，分别比较冷启动、暖启动和稳态有效监督吞吐。训练质量应以同一评测协议下的真实模型结果为准。
