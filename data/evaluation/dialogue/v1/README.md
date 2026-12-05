# 中文对话留出集 v1

这组原创样例包含 16 段对话，覆盖日常问答、上下文记忆、人名保持、地点与数字、指令遵循、同义问法和新场景组合。多轮样例也涵盖日期更正、否定约束、剩余预算、未完成任务和用户偏好。适合验证评测流程及人工抽查。保持样例与训练、验证和模型选择数据隔离。正式对比使用实际 checkpoint 对应的数据审计，报告中的 `test_fingerprint` 和 `test_plan_fingerprint` 用于确认两次运行使用了相同语料和判分安排。

在 WSL 的仓库根目录运行，对本地 SFT 传入训练对应的审计报告。

```bash
python -m scripts.evaluation.sft_compare \
  --sft-model-tag "$SFT_TAG" --sft-audit "$SFT_AUDIT" \
  --test novel exact data/evaluation/dialogue/v1/novel_exact.jsonl \
  --test paraphrase exact data/evaluation/dialogue/v1/paraphrase_exact.jsonl \
  --test novel review data/evaluation/dialogue/v1/novel_review.jsonl \
  --test multi_turn exact data/evaluation/dialogue/v1/multi_turn_exact.jsonl \
  --test multi_turn review data/evaluation/dialogue/v1/multi_turn_review.jsonl \
  --max-new-tokens 32 --output "$REPORT_PATH"
```

`turn_outcomes` 中的结束原因和跳过原因互斥，合计等于该组计划轮数。空回复和重复是可重叠的附加诊断。`repeated_phrase` 标记连续出现至少三次的 4–32 字符片段，`repeated_reply` 标记同一对话中重复的完整回复，最少 8 字符。两项均适合定位人工复核案例。`unexpected_end` 表示生成在预算内返回且末尾没有停止 token，推理异常仍由 CLI 抛出。

`review` 样例由人工核对回复是否自然、是否保持原始事实、是否完成所有指令。`exact` 样例沿用 NFC 与首尾空白归一化。多轮样例分别跑参考历史和生成历史，两个回放沿用相同的用户消息。上下文不足会降低生成覆盖率，解读分数时应同时查看 `paired_generated` 和 `turns`。

可自动判分的组还会输出 `paired_score`。其中 `improved` 和 `regressed` 分别统计 Base 答错后 SFT 答对、Base 答对后 SFT 答错的轮次。`paired_score.delta` 以两边均生成的轮次为分母，仅在至少存在一轮共同生成时计算。原有 `delta` 仍以全部计划轮次为分母，因此也反映生成覆盖率的变化。


## 匿名人工评测

生成报告后导出双盲评审包。只将 `review.json` 交给审核员，`private-key.json` 和随机种子由组织者保管。重新导出相同顺序时可用 `--seed` 提供私钥中记录的种子。每个 A/B 回答显示它实际使用的上文。请勿修改评审包中的上下文或原始回答。

~~~bash
python -m scripts.evaluation.sft_human_review export --comparison "$REPORT_PATH" --output-dir review
python -m scripts.evaluation.sft_human_review summarize --bundle review/review.json --private-key review/private-key.json --reviews reviewer-a.jsonl --reviews reviewer-b.jsonl --output human-summary.json
~~~

评分 JSONL 每行对应一位审核员的一条样本。将下例中的指纹和样本 ID 换成评审包里的实际值。

~~~json
{"reviewer":"reviewer-a","bundle_fingerprint":"<fingerprint>","sample_id":"<sample_id>","scores":{"A":{"correctness":4,"emotional_appropriateness":"N/A"},"B":{"correctness":3}},"preference":"A","reason":"A 保留了上轮的地点。","notes":""}
~~~

评分取 1–5，缺失可省略或写 `null`，情感适切性可写 `"N/A"`。偏好为 `A`、`B`、`tie` 或 `both_fail`。配对差值按对话等权汇总，置信区间按对话 Bootstrap。正确性相关性使用可自动评分样本的对话平均值。

最终测试记录需要真实的文章来源字段。若只提供不同问题而文章来源相同，评测仍会阻止 Train/Val 和 Test 重叠。可选的逐轮规则写在 `metadata.evaluation_checks` 下，键为从 0 开始的 assistant 消息索引。维度为 `entity`、`number` 或 `instruction`，值是现有 verifier 定义。示例为 `{"evaluation_checks":{"1":{"entity":{"type":"contains","contains":["杭州"]}}}}`。

生成指标的停止率、空回复率和截断率以实际生成轮次数为分母。另行报告计划轮数用于判断覆盖率。Distinct-1/2 在各评测分组内按非空白字符计数，二元组不跨回答边界。

`dialogue_eval` 和 `sft_compare` 默认使用 greedy。传入 `--generation-profile sampling` 可用固定采样参数进行对照。报告记录实际的 temperature、top-k、top-p 和 seed。

### 摘要保真度

用留出的多轮 JSONL 运行 `python -m scripts.evaluation.summary_fidelity --model-tag "$SFT_TAG" --input "$CASES" --output "$REPORT" --context-limit 512`。每行用 `messages` 保存对话，最后一轮是依赖早期事实的问题和标准答案，顶层 `verifier` 可写为 `{"type":"exact","expected":"广州"}`。历史长度需超过限额，同时能完整放入 checkpoint 的模型窗口。

报告逐条对照完整历史和实际摘要压缩后的正确性。压缩未触发、摘要不可用或完整历史超出模型窗口的样例各有状态，只对成功压缩的配对打分。可用人名、数字、日期、否定和待办任务构建不同问题。
