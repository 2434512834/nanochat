# Checkpoint 发布与恢复

| 用途 | 选择规则 |
| --- | --- |
| `resume` | 校验同任务的权重、全部优化器 rank、数据游标、RNG、调度、精度和运行身份。 |
| `initialize` | 校验父阶段的 `final` 发布、模型、Tokenizer、血缘和所要求的优化器状态。 |
| `inference` | 默认使用该阶段通过发布验证的 `final`。 |
| `evaluate` | 使用指定模型边界。默认阶段选择仍检查正式发布。 |
| `diagnostic` | 显式提供 tag 和 step，可检查未发布权重。CLI/Server 使用 `--diagnostic-checkpoint`，SFT 使用 `--diagnostic-init`。 |

多个合格运行同时存在时，指定 `--init-model-tag` 或 `--model-tag`。明确提供的 step 或 checkpoint ID 必须匹配实际目标。`latest` 是可恢复更新边界，`best` 是可比较验证协议下的最佳指标边界，`final` 是该阶段的正式发布。标签引用 step 和 checkpoint ID。

Base 在终点验证、CORE 与生成前写入权重、rank 优化器文件及恢复状态。各 rank 在 staging 目录完成持久化，权重与优化器文件到位后才用元数据发布 checkpoint。文件清单绑定文件名、长度和 SHA256。终点评测逐项原子记录结果。恢复时读取已经提交的任务结果，并执行剩余评测。`finalize_base_checkpoint` 原子提交终点元数据，再更新 `labels.json`。评测和标签写入使用原来的训练 checkpoint ID。

读取器支持 checkpoint 容器 v2 和模型配置 v3。带优化器分片的 checkpoint 还须绑定训练执行版本 v1。旧容器、旧模型配置、FP16 模型配置以及缺少训练执行绑定的优化器 checkpoint 会在读取权重前被拒绝。Base 通过 `optimization_run.updates_complete` 表示已完成计划更新，`terminal_evaluation` 保存逐项结果，`terminal_work_complete` 表示配置的终点任务已原子提交。元数据另外固定训练预算、调度、打包游标、各 rank RNG、模型配置、精度、Tokenizer SHA256 与数据指纹。SFT 使用报告协议 3，并将资格门槛、评测数据指纹和父 checkpoint 身份绑定到运行记录。

| 阶段状态 | 行为 |
| --- | --- |
| `in_progress` | 可恢复的中间训练边界。 |
| `evaluation_pending` | Base 已完成更新，终点任务或发布待完成。 |
| `evaluation_failed` | 保留可恢复权重并返回非零；记录失败任务。 |
| `evaluation_unqualified` | SFT 已完成终点验证，资格未通过。返回非零并保留权重。 |
| `complete` | 已执行该阶段配置的终点工作。Base 只有在最终 Val BPB 有效时才发布 `final`。 |
| `early_stopped` | SFT 由合格开发集结果触发提前停止。终点评测通过后可以发布。 |
| `signal_stopped`、`budget_stopped` | 保存到上一次已完成更新。恢复时沿用原任务的更新预算与训练配置。 |

机器查询 `python -m scripts.training_result checkpoint "$NANOCHAT_BASE_DIR" TAG base` 成功时仅在 stdout 输出步数。错误由 stderr 和非零退出码报告。训练日志中的更新计数与 CLI 结果应使用完整 checkpoint 核对。Base 默认每 900 秒检查一次周期保存机会。遇到文件写入失败时，优先从前一个完整提交的边界恢复。
