# 安全对齐与答案校准

人工复核的偏好源包含 `reviewed: true`、`split`、`group_id`、`category` 与 DPO 支持的消息、chosen、rejected 字段。使用 `scripts.data.build_safety_preferences` 导出独立训练和验证文件，再交给 `scripts.preference.chat_dpo --preference-train … --preference-val …`。在另一套 `behavior_eval` 样本上比较 `safe_request` 的误拒率和正常回答准确率，以及 `risk_request` 的正确处理率。评测使用独立人工标注或明确的任务验证器。

分别对本地校准集和测试集运行 `scripts.evaluation.score_answers --tasks … --model-tag … --model-step … --output …`。此入口以回答生成 token 的平均对数概率作为原始分数，并用任务验证器生成正确性标签。校准集和测试集应使用相同 Checkpoint、采样配置及记录规范。

```powershell
python -m scripts.evaluation.calibrate_answers --fit D:/reports/calibration-scores.jsonl --test D:/reports/test-scores.jsonl --max-risk 0.1 --output D:/reports/calibration.json
```

报告输出独立测试的 ECE、Brier、NLL、可靠性分箱、风险覆盖曲线和选择性准确率。拟合、测试和推理都要绑定同一 Checkpoint SHA256 与生成评分协议。调用 `should_answer(score, calibration, checkpoint=checkpoint, generation=generation)` 应用阈值，返回 `False` 时可给出主动拒答。部署前需确认目标任务上的覆盖率。
