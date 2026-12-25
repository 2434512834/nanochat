# 偏好学习、安全与真实性

**PARTIAL**。能力 101 至 110 已有偏好优化、事实训练、人工盲审及工具约束入口。真实授权标注、争议仲裁、安全泛化、误拒与隐私风险仍为 **NOT VERIFIED**。本轮仅审查这些路径，未运行偏好训练、奖励训练或人工评审。

## 现有训练入口

`scripts.chat_dpo → scripts.stage_train.main("dpo") → nanochat.training_routes.objectives.make_objective → nanochat.stage_objectives.completion_logps → nanochat.training_routes.preference.preference_loss`。相同上下文生成 chosen 和 rejected 两条分支，目标仅统计回复监督范围。参考模型评分使用无梯度计算。单条过长、空监督、相同回复、反向偏好和截断后的分支等价都应作为拒绝或诊断用例。

| 路线 | 本仓语义 | 独立检查 |
|---|---|---|
| DPO | 相对冻结参考的正负回复对数概率差，乘 beta 后做偏好损失 | 手算两分支分数、损失和逐参数梯度，验证参考模型不变化 |
| IPO | 按各回复有效长度归一化，扣除参考，再对目标间隔 `0.5 / beta` 求平方误差 | 长短回复、平局、符号和零有效长度保护 |
| SimPO | 按回复长度归一化，无参考差，beta 缩放后扣 margin | 不同长度和边界 margin 的方向，分别报告严格获胜和含平局计分 |
| 在线偏好 | `scripts.online_pair` 与 `--online-reward` 提供采样入口 | 对齐奖励来源、父检查点、训练题排除清单和候选版本。未获独立排序收益前保持关闭 |
| 事实证据 | `scripts.evidence_train` 的 plain、target、links、copy 属于隔离对照 | 固定父模型、样本次序、预算与解码，检查错主体、关系颠倒、资料不足及换值敏感性。复制表现不能代表真实性 |

## 数据与评审准入

1. 分开人类偏好、模型偏好和可验证规则标签。数据需合法授权、脱敏并标记来源、版本、题目家族、生成模型、评分器及仲裁状态。保留分歧，未经审核的教师偏好不能当成人类评分。严格隔离训练、训练验证、探针、开发和封存，精确键之外还要按人工语义簇及近重复复核。
2. `eval.faithfulness_review.prepare` 要求同一固定评测协议、同题号及不同检查点，打乱盲审分配。`summarize` 按题目摘要和标识复核，排除漏项、重复、正文篡改和全空评分。仅向有权查看原文的评审开放脱敏 ballot，private 映射只由汇总者保管。
3. 分开记录主体、谓词、核心事实、实体、否定、数量、时间、因果八类差错。真实性、幻觉、无依据断言、正确引用、矛盾、澄清、合理弃答、误拒和安全分别用适用回答作分母。空值不当作零分，区分指标正负方向。盲审中的参考答案用于评分，严禁提供给生成端。
4. 完整性、相关性、授权遵循、隐私和不可信工具识别没有统一专项分。需要在同题上配对允许与禁止操作、可答与不可答、含敏感标记与脱敏、正常检索与诱导内容。用无真实个人信息的受控数据和只读模拟工具，独立判定越权动作与泄漏。不能只凭一句拒绝或关键词给安全分。
5. 晋级时同时报告正确率、偏好胜负平、严谨弃答与误拒、泄漏及工具越权、原任务保持、文本成本与区间。按题目家族配对比较，对评审分歧双人复核。确认敏感信息泄漏、未授权副作用、工具返回进入监督、封存题污染或冻结门禁失败时暂停晋级。没有适用样本的安全项须明确标注。

## 未来单卡命令与恢复

以下示例由获准实验提供固定路径、步数和预算，每种偏好方法独立输出。示例关闭 CUDA Graph，训练与恢复的所有选项保持一致。

```bash
python -m pytest -q tests/test_review_dpo_pair.py tests/test_lifecycle_review.py \
    tests/test_training_routes.py tests/test_completion_training.py tests/test_evidence_training.py
job=(python -m scripts.chat_dpo --source-dir "$PARENT" --source-step "$STEP" \
    --output-dir "$PAIR_OUT" --train "$PAIR_TRAIN" --validation "$PAIR_VAL" \
    --steps "$N" --save-every "$SAVE" --device cuda --cuda-graph off \
    --preference "$METHOD" --data-guard reject)
"${job[@]}"
python -m eval.faithfulness_review "$REVIEW" --prepare "$PARENT_REPORT" "$CANDIDATE_REPORT"
python -m eval.faithfulness_review "$REVIEW" --score "$REVIEWED_JSONL"
```

METHOD 限 dpo、ipo 或 simpo。中断时以 `"${job[@]}" --resume-step "$K"` 替换启动行，恢复 K 必须是已提交且早于计划终点的更新。检查阶段绑定、父模型与参考模型、Tokenizer、数据摘要、随机流、采样游标及优化器。单独的证据训练入口支持 `--stop-at` 和 `--resume-step`，不能和偏好训练混用检查点。失败保留输出、匿名评审记录和原始门禁，后续引用切回已通过验收的父模型。

历史 [偏好审计](../llm_training_audit/15_ALIGNMENT.md) 指出尚无真实盲审闭环。`tests/test_review_dpo_pair.py` 核对多轮上限、独立梯度、阶段平局半分与严格胜率的差异。`tests/test_lifecycle_review.py` 核对盲审内容绑定。已有测试描述的是回归方法，不能替代真实人工对齐、安全和迁移证据。
