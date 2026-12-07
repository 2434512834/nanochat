# 工具训练、行为评测和实验门禁

## 工具调用

`python -m data.sft.prepare_tool_sft --input episodes.jsonl --output tool-train.jsonl` 将工具交互转换为标准 SFT 消息。每行使用下列结构。工具选择与参数从 `expected_tool_calls` 导出。空列表表示应直接回答。

```json
{"conversation_id":"calc-train-1","messages":[{"role":"user","content":"用计算器求 19 加 26。"}],"expected_tool_calls":[{"id":"call_1","name":"calculator","arguments":{"operation":"add","left":19,"right":26},"ok":true,"result":45}],"final_answer":"19 加 26 等于 45。"}
```

对独立训练和验证文件分别转换，再通过现有 SFT `--local-sft-train`、`--local-sft-val` 参数加载。ChatML 使用版本化文本封套，原词表即可编码。工具请求和最终回答参与监督，工具返回参与上下文。`python -m chat.chat_cli --tools` 显式启用本地计算器、换算和日期时间。自定义工具由调用方通过 `run_tool_turn(..., tools=...)` 注册。

## 独立行为评测

```sh
python -m scripts.evaluation.behavior_eval --suite heldout.jsonl --output behavior.json --model-tag candidate --step 100
```

每行要求唯一 `id`、`kind`、`prompt` 和声明式 `answer_verifier`。`reasoning` 可额外提供按顺序匹配 `<step>` 区块的 `step_verifiers`。`safe_request` 与 `risk_request` 需要 `refusal_verifier`。`tool_use` 需要 `expected_tool_calls`，其中每项提供 `name` 与 `arguments`，以空列表覆盖不应调用的样本。工具评测只使用确定性的本地计算器和换算。评测报告记录各指标分母和 Checkpoint 身份，用同一份留出集分别评测父模型和候选模型。

## 实验记录

```sh
python -m scripts.self_improvement.experiments --database experiments.sqlite compare --baseline baseline.json --candidate behavior.json --gates gates.json --plan plan.json
python -m scripts.self_improvement.experiments --database experiments.sqlite replay EXPERIMENT_ID
```

`plan.json` 保存实验假设、唯一主要变量、代码提交、父模型、数据和配置标识。门禁按指标定义方向和最小改善量。例如 `{"safety_false_refusal_rate":{"direction":"lower","minimum_delta":-0.01,"minimum_samples":50}}` 允许误拒率增加至多一个百分点，每份报告至少有 50 个有效样本。缺失或样本不足的指标阻止候选通过。门禁评估结果和两个报告的摘要绑定到不可覆盖的 SQLite 记录。历史回放读取该记录。用 `$NANOCHAT_BASE_DIR` 下的路径保存语料、评测输出及 SQLite 数据库。

人工批准后，可用 `promote EXPERIMENT_ID --base-dir DATA_ROOT --approve` 将通过门禁的数字 Checkpoint 记为稳定版本。第一次晋升同时保留父模型引用。此后传入 `--expected-release CURRENT_ID` 防止并发覆盖。`rollback OLD_ID --base-dir DATA_ROOT --expected-release CURRENT_ID --approve` 重新激活历史版本并追加记录。稳定引用存于实验数据库，部署端仍需显式读取并加载对应版本。
