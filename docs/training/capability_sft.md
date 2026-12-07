# 能力型 SFT

通过 `scripts.sft.chat_sft` 的 `--local-sft-train` 和 `--local-sft-val` 读取本地消息 JSONL。推理样本用 assistant 的 `reasoning_content` 保存推理轨迹，用 `content` 保存最终答案。按问题来源独立准备训练、验证和评测语料。

工具样本用 `nanochat.protocol.tool_calls.render_tool_call` 编码 assistant 调用，用 `tool_result_message` 生成关联的 tool 消息。调用及最终答案参与监督，Runtime 返回的 tool 消息在 SFT 中遮蔽。用 `chat.tool_runtime.run_tool_turn` 运行受工具白名单和调用次数约束的多轮调用。在线搜索和天气需要单独适配器和受控评测资产。

```powershell
python -m scripts.evaluation.behavior_eval --suite D:/corpora/behavior-test.jsonl --source sft --model-tag capability --step 1000 --output D:/reports/capability.json
```

套件用 `reasoning` 和 `tool_use` 类型。推理样本配置 `answer_verifier` 及逐步 `step_verifiers`，工具样本配置 `expected_tool_calls` 与 `answer_verifier`。报告分别记录格式、答案、步骤、工具选择、参数、执行和任务成功率。

`data.sft.prepare_tool_sft` 的输入 `messages` 截止到用户请求，`expected_tool_calls` 每项提供 `id`、`name`、`arguments`、`ok`、`result`。转换命令追加调用、结果及 `final_answer`。行为评测的 `expected_tool_calls` 每项只提供 `name` 和 `arguments`，验证器使用 `type` 字段，例如 `{"type":"exact","expected":"3"}`。

工具评测与 Runtime 共用内置注册表。日期时间用例按 `--tool-reference-time` 给出的带 UTC 偏移量的固定时间执行，默认 `2000-01-01T00:00:00+00:00`。评测报告记录工具名称和固定时间，确保比较使用相同条件。
