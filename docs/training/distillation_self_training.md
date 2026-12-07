# 文本蒸馏与自训练

准备两个本地 MultiDomainTask 数据集。生成集用于候选采样，独立集用于评估下游模型。命令检查两套样本的精确提示指纹，派生题仍需事先按来源分组。

单条 JSONL 示例为 `{"id":"arithmetic-01","domain":"math","prompt":"2 + 2 = ?","target":"4","verifier":{"type":"exact","expected":"4"}}`。

```powershell
python -m scripts.data.distill_verified --tasks D:/corpora/generate.jsonl --heldout-tasks D:/corpora/test.jsonl --kind teacher --model-source sft --model-tag teacher --model-step 1000 --samples 4 --output D:/corpora/distilled.jsonl --report D:/reports/distilled.json
```

`--kind student` 走同一采样和筛选链。命令复用真实 rollout 与任务验证器，移除截断、错误和完全重复的候选，记录模型 Checkpoint、生成配置和数据指纹。用生成的 JSONL 加入下一轮 SFT，再与父模型在固定独立集上比较。可选的 logits 和 hidden-state 蒸馏属于单独的实验路径。

默认保留语料的原始提示。显式指定 `--process-steps` 时附加过程监督提示，长模板和生成预算均占用模型上下文。
