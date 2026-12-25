# 监督学习、轨迹蒸馏与动作偏好

下例沿用 [首页](README.md) 环境变量。命令各自从指定父模型启动。需要自动串联时见[阶段配方](10_FORMAL_RUN.md)。

## 04 Agent SFT

```bash
python -m scripts.distill_train --source-dir "$MODEL" --source-step "$STEP" \
  --train "$DATA/sft/train.jsonl" --validation "$DATA/sft/dev.jsonl" \
  --output-dir out/agent-sft --steps 4 --save-every 2 --device cpu \
  --agent-audit --data-guard reject --cuda-graph off
```

沿用阶段训练器的 `response_ce`。原生 renderer 先序列化工具说明、用户消息、JSON 动作和真实观察。每轮反馈使用用户通道，可能包含用户临时更正。标为 `train=false` 的 assistant 保留在可见历史，移除标记后再渲染，屏蔽本轮正文与结束符。只有正确动作、澄清、拒绝与最终提交获得正向监督。

标签取下一 token，阶段层忽略值为 `-100`，GPT 原生监督损失层转换为 `-1`。整条轨迹必须在容量内且有有效目标，按累积窗口的有效标签数归一化。`agent_updates.jsonl` 中的 `families` 按任务族记录样本和 token 数。`action_tokens` 和 `answer_tokens` 分别统计非结束动作和 finish 整段，含停止符。`argument_tokens` 为与顶层参数值字节范围相交的 token 子集，不能再加一次。`observation_tokens` 记录后续观察正文，`masked_tokens` 与 `supervised_tokens` 以移位后标签为准。另有 `valid_action_count` 和 `valid_episode_count`。

`mixed_alignment` 通过 `--task`、`--sampling-schedule` 和 `--agent-token-mixture` 控制不同来源的有效监督份额。默认普通中文 80%，Agent 20%。按已服务 token 与目标权重之比优先选择相对不足的来源，也计入当前累积窗口已选样本。一条轨迹不会拆分，短训练可能偏离目标。实际比例从检查点 `stage_training.agent_audit.split_tokens` 和 `family_totals` 读取。

## 05 行为克隆与 KD

```bash
python -m scripts.distill_train --source-dir "$MODEL" --source-step "$STEP" \
  --train "$DATA/kd/train.jsonl" --validation "$DATA/kd/dev.jsonl" \
  --output-dir out/agent-kd --steps 4 --device cpu --cuda-graph off \
  --agent-audit --example-storage disk --data-guard reject

python -m scripts.agent_data distill --input "$DATA" --output out/local-kd \
  --source-dir "$MODEL" --source-step "$STEP" --role teacher --device cpu \
  --attempts 2 --temperature 0.8 --reply-budget 192 --episode-budget 1024
```

数据生成时默认提供可验证的规则轨迹。默认 SFT 与规则 KD 可能使用完全相同的示范，连续运行会重复曝光。可单独选择一个阶段，或在流水线指定 `--kd-data out/local-kd` 使用通过验证的本地教师轨迹。学生拒绝采样使用 `--role student` 和学生检查点。此处是序列蒸馏，不要求外部服务。需要额外 logits 蒸馏时原训练器支持同词表 `--teacher-dir`、`--teacher-step`、`--soft-weight` 等参数。

任何失败、未完成、越权或不满足显式约束的示范都不得作为正向轨迹。失败记录独立保存。教师数据的 train 和 dev 都须非空且来源清单一致。旧 `scripts.kd_generate` 对 v2 明确引导使用新入口，避免丢失训练掩码或来源。任务正确性以受信任的环境与验证器为限。

## 06 动作级 DPO

```bash
python -m scripts.chat_dpo --source-dir "$MODEL" --source-step "$STEP" \
  --train "$DATA/dpo/train.jsonl" --validation "$DATA/dpo/dev.jsonl" \
  --output-dir out/agent-dpo --steps 1 --device cpu --beta 0.1 \
  --agent-audit --data-guard reject --skip-prompt-logits --cuda-graph off
```

每个偏好对的两侧共享同一段可见历史，候选各为一个动作。正确侧来自通过终态检查的轨迹，错误侧从同一环境重建前缀再执行。仅有路径差异无法证明动作错误时改选明确错误的终止动作。若两侧完全相同或分词后相同，编码拒绝该样本。

历史观察和此前 assistant 轮全部屏蔽。评分只覆盖当前回复和结束符，模型与冻结参考使用相同上下文。DPO 以偏好对为权重，token 统计包括两侧。普通中文偏好可独立使用原 `scripts.chat_dpo` 加载普通数据。
