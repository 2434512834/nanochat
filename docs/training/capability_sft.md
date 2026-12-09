# 能力型 SFT

通过 `scripts.sft.chat_sft` 的 `--local-sft-train` 和 `--local-sft-val` 读取本地消息 JSONL。推理样本用 assistant 的 `reasoning_content` 保存推理轨迹，用 `content` 保存最终答案。按问题来源独立准备训练、验证和评测语料。

工具样本用 `nanochat.protocol.tool_calls.render_tool_call` 编码 assistant 调用，用 `tool_result_message` 生成关联的 tool 消息。调用及最终答案参与监督，Runtime 返回的 tool 消息在 SFT 中遮蔽。用 `chat.tool_runtime.run_tool_turn` 运行受工具白名单和调用次数约束的多轮调用。在线搜索和天气需要单独适配器和受控评测资产。

```powershell
python -m scripts.evaluation.behavior_eval --suite D:/corpora/behavior-test.jsonl --source sft --model-tag capability --step 1000 --output D:/reports/capability.json
```

套件用 `reasoning` 和 `tool_use` 类型。推理样本配置 `answer_verifier` 及逐步 `step_verifiers`，工具样本配置 `expected_tool_calls` 与 `answer_verifier`。报告分别记录格式、答案、步骤、工具选择、参数、执行和任务成功率。

## Instruction SFT 联合过程监督

把 Zero-shot 和 Few-shot 作为提示方式，把 Freeform 和 Structured 作为输出格式。用 `--sft-mixture-config` 混合四种组合。Few-shot 示例放在 user 或 system 消息中，示例 token 的监督掩码为 0。正确推理写入 `reasoning_content`，最终答案写入 `content`。例如：

```json
{"messages":[{"role":"user","content":"计算 2+3，并逐步说明。"},{"role":"assistant","reasoning_content":"<step>[理解] 求两数的和。</step>\n<step>[计划] 做加法。</step>\n<step>[推理] 2+3=5。</step>\n<step>[检查] 5-3=2。</step>","content":"<answer>5</answer>"}],"sft_options":{"cot_prompt_mode":"zero_shot","cot_output_format":"structured","problem_id":"add-2-3","truncation":"error"}}
```

过程训练和验证使用独立 JSONL，标签作用于截至当前步骤的候选前缀。例如：

```json
{"problem_id":"add-2-3","prompt":"计算 2+3。","steps":[{"text":"把 2 和 3 相加。","audit_label":"valid_step"},{"text":"2+3=6。","audit_label":"introduces_error"},{"text":"上一步有误，2+3=5。","audit_label":"corrects_error"}]}
```

```bash
python -m scripts.evaluation.process_supervision_audit --input "$PROCESS_TRAIN" --output "$PROCESS_AUDIT"

python -m scripts.sft.chat_sft --attention-backend sdpa --model-source base --model-tag "$BASE_TAG" \
  --model-step "$BASE_STEP" --output-model-tag "$SFT_TAG" --sft-mixture-config "$COT_MIXTURE" \
  --process-train "$PROCESS_TRAIN" --process-val "$PROCESS_VAL" --process-loss-weight 0.35 \
  --process-head-lr 0.0001 --process-steps-per-microbatch 1 --profile-jsonl auto
```

每个 micro-batch 的 CoT 行和候选前缀行共享一次 GPT 主干前向。CoT 行计算 Token CE，候选行各自取步骤末尾隐藏状态计算 BCE。两个损失按整个累积窗口的有效 assistant token 数和有效标签数分别归一化，再按给定权重求和。`unverifiable` 保留为后续上下文且不计入 BCE。在训练和验证间以 `problem_id` 绑定同一题的提示变体和过程候选。

联合模式当前支持单 rank。默认 `--process-loss-weight 0` 时使用现有普通 SFT。联合精确恢复沿用 `--resume --model-source sft`，要求相同训练和验证内容、模型及训练设置。过程头、采样游标、RNG 与适用的 GradScaler 状态保存在受 SHA-256 保护的 optimizer 工件中。生成继续从原有 GPT 权重加载。训练 profile 记录 `token_loss`、`process_loss`、`total_loss`、逐步指标及四种组合的消费量。上面的权重是用法示例。

## 独立 PRM 与 RL 过程奖励

用带逐步标签的 JSONL 训练过程奖励模型（PRM）。例如 `{"prompt":"解方程 2x=6","steps":[{"text":"两边除以 2","label":1},{"text":"所以 x=2","label":0}]}`。每个标签监督截至该步的推理前缀。按题目来源拆分训练、验证和独立评测数据。

```bash
python -m scripts.prm.chat_prm --model-tag "$SFT_TAG" --model-step "$SFT_STEP" \
  --process-train "$PRM_TRAIN" --process-val "$PRM_VAL" --output "$PRM_CHECKPOINT"

python -m scripts.rl.chat_rl --model-tag "$SFT_TAG" --model-step "$SFT_STEP" \
  --output-model-tag "$RL_TAG" --task-train "$RL_TRAIN" --task-val "$RL_VAL" \
  --reasoning-mode --process-step-prompt --process-reward-model-checkpoint "$PRM_CHECKPOINT" \
  --prm-credit-assignment step --prm-weight 0.25 --prm-reference-mean "$PRM_REFERENCE_MEAN"
```

`step` 模式把 `PRM 权重 ×（步骤分数 − 参考均值）` 加到该 `<step>…</step>` 块内完整落入的采样 token 的策略优势值上。最终答案和结束符沿用任务奖励。一个采样组内只要有候选截断、格式无效或步骤无法与 token 对齐，整个组就只使用原有奖励。默认的 `trajectory` 模式仍按整条轨迹的步骤均分计算奖励。

用 `scripts.prm.freeze_rollouts` 在开发集采样，再用 `scripts.prm.rollout_audit` 和冻结的 PRM 统计步骤格式覆盖率及参考均值。训练日志中的 `prm_rollout` 事件记录步级奖励是否应用。用独立题集比较训练前后的答案正确率和步骤全对率。

## 最终答案监督（Outcome Supervision）

在现有 Instruction SFT 命令中加 `--outcome-supervision-weight 0.5`，可对参考答案 token 加权。将经核验的推理步骤放在 assistant 的 `reasoning_content`，将参考答案放在 `content`。Zero-shot 的指令和 Few-shot 的示例可以放在 user 或 system 内容中，Structured CoT 的段落和步骤写入推理轨迹。

```bash
python -m scripts.sft.chat_sft --attention-backend sdpa --model-source base --model-tag "$BASE_TAG" \
  --output-model-tag "$SFT_TAG" --local-sft-train "$SFT_TRAIN" \
  --local-sft-val "$SFT_VAL" --outcome-supervision-weight 0.5
```

`λ` 为额外的答案权重，默认 `0`。训练目标为 `(全部有效 assistant token 的损失之和 + λ × 答案区 token 的损失之和) / 全局有效 assistant token 数`。`λ=0.5` 时答案 token 权重为 `1.5`，推理和工具调用等已有目标权重为 `1`，输入与 padding 仍被遮蔽。标在 `content` 中的 `<answer>` 定界符也属答案区。Liger 配置在启用答案加权时使用原生分块 CE。验证 BPB 保持与已有 SFT 的计量口径一致，精确续训要求权重配置一致。

这项监督以数据中的参考答案为目标，数据准备阶段应核验答案。联合 SFT 可以另行启用逐步 BCE。生成评测分别统计最终答案正确率、推理格式、单步正确率和步骤全对率。

## 工具样本

`data.sft.prepare_tool_sft` 的输入 `messages` 截止到用户请求，`expected_tool_calls` 每项提供 `id`、`name`、`arguments`、`ok`、`result`。转换命令追加调用、结果及 `final_answer`。行为评测的 `expected_tool_calls` 每项只提供 `name` 和 `arguments`，验证器使用 `type` 字段，例如 `{"type":"exact","expected":"3"}`。

工具评测与 Runtime 共用内置注册表。日期时间用例按 `--tool-reference-time` 给出的带 UTC 偏移量的固定时间执行，默认 `2000-01-01T00:00:00+00:00`。评测报告记录工具名称和固定时间，确保比较使用相同条件。
