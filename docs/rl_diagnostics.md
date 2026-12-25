# GSM8K RL 诊断与验收

在 WSL 项目根目录使用训练环境。命令针对 scripts.chat_rl 的 GSM8K 训练。固定温度 1、Top-K 0，保留原始二值奖励。训练继续拒绝 FP16，使用 BF16 或 FP32。没有启用 KL 正则、过程奖励、长度塑形或过滤。

## 训练前

`--init-lr-frac` 必须大于零。单个参数组可以使用零学习率，冻结辅助模块后必须至少有一个可训练参数组的学习率为正。恢复时也会检查各组的初始学习率与保存的训练配置是否一致，拒绝全零学习率的旧检查点。

```bash
python -m scripts.rl_audit
```

默认读取 eval/rl_reward_checks.jsonl。每行提供 id、reference、response、expected。预期值为 0、1 或 "invalid_reference"。可传 --cases 指定独立人工标注的 JSONL。默认样例仅验证格式和已知边界；上线前另做盲审，尤其关注伪造标记、解释中的答案、截断与工具输出。评分器只验证最终答案，不能识别所有错误推理。

## 训练时

在原有 chat_rl 命令后按需追加下列参数。各 Rank 使用相同设置。

- `--audit-logp` 从实际抽样概率中读取选中动作的 LogP，复用训练前向。每个 Rank 比较首个有动作的混合奖励微批，按有效 Token 数全局加权。采集和归约仍有开销。
- 同时指定 `--audit-logp-update` 时，更新前后各用评估模式重放一次相同微批，避免将训练时的 Dropout 误计为参数更新。两个选项随检查点恢复。旧版已开启 LogP 审计的检查点保留重放行为。旧日志采用训练前向作为基线，启用 Dropout 时不宜直接比较新旧日志中的更新幅度。
- 新训练的评估长度和工具默认沿用 Rollout 配置。可用 `--eval-max-new-tokens` 和 `--eval-tools` 单独指定。恢复时沿用保存的评估配置。
- GSM8K 要求全文只有一个 `####`，且最终答案单独占最后一行。正文中另含该标记的回答按错答处理。比较历史成绩时，应使用同一评分规则重新评测两组模型。
- `--audit-trajectories` 在本地运行记录目录写 trajectories_rankN.jsonl。内容包含可还原的提示 Token、生成正文、Token、采样掩码、评分、停止原因和工具事件。可能含敏感训练数据，默认关闭。续训时需要显式重新开启。记录发生于训练更新之前，不能据此推断更新成功。
- 默认记录每窗口生成长度 P50/P95、长度耗尽率、截断与非截断正确率、达到预算 90% 的正确率、缺失或多重答案标记、工具失败、零动作轨迹和混合组目标占比。长度分位数使用全局最近秩。没有分母时报告 null。普通错误回答保留，技术故障在各 Rank 汇总后终止。

固定前缀上的 fixed_policy_kl_before_after 使用完整词表 KL(P_before || P_after)。rollout_train_logp_max_abs 比较同一动作的缓存生成概率与训练重算概率。sampled_logp_update_mae 比较更新前后的动作对数概率。sampled_parameter_update_ratio 只测代表性参数样本。以上数值不能相互替代。

## 训练后

选择同一运行尝试的目录和对应的模型步数。把示例路径替换为实际路径。

```bash
ckpt="$NANOCHAT_BASE_DIR/chatrl_checkpoints/my-model"
attempt="$ckpt/run_records/RUN_ID/ATTEMPT_ID"
python -m scripts.rl_audit --events "$attempt/events.jsonl" \
  --checkpoint-dir "$ckpt" --step 100 \
  --before reports/sft.json --after reports/rl.json --max-accuracy-drop 0.01
```

使用同一固定题集、工具模式、模板和评分协议生成两份报告。按实验预先设定 --max-kl、--max-logp-gap 和 --max-update-ratio，超过阈值或缺少所需探针时验收失败。阈值只用于离线告警。未指定的检查不计入通过结论。命令只读，输出 JSON，失败返回非零退出码。单次中断或无更新的尝试不会被判定为完整训练。恢复检查验证优化器分片清单、数据游标、计数与 RNG 结构，不能代替实际重启并比较权重。

```bash
python -m scripts.rl_audit --trajectories "$attempt"/trajectories_rank*.jsonl
```

默认只统计原始奖励基线。review_candidates 最多列出 50 条人工抽检索引，按 attempt、rank、cursor 和组内行号定位。达到生成上限只记录为长度停止，普通错答保留。

两项实验均在 `experiments/rl_overlong.py` 中，默认关闭，等待人工核验。需要离线对照时，每次只给上面的命令追加一组选项。

1. 先核验 `--length-experiment shaping --shadow-penalty 0.2`。在生成预算最后 10% 线性扣分，保留原始奖励和轨迹。
2. 再核验 `--length-experiment filtering`。仅在对照中排除 finish_reason 为 length 的轨迹，过滤后不足两个样本的组不计入该对照。

对照只描述已记录的轨迹，无法预测训练后的准确率。两项均未接入训练。
