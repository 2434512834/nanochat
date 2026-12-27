# 能力评测

四类口径独立输出。native 只生成首轮 JSON，不执行动作，任务成功数为 null。model 调用真实本地模型逐轮决策。constrained 约束 JSON 对象语法，不自动修正工具和必填参数。replay 只检验环境。generalization 额外强制输入为 test 并要求 SHA256。

|模式|样本|JSON 合法|Schema 合法|成功|
|---|---:|---:|---:|---:|
|原生首轮|30|0%|0%|N/A|
|自主环境交互|30|0%|0%|0/30|
|约束环境交互|30|100%|0%|0/30|
|参考回放|30|见报告|见报告|30/30|
|冻结泛化，自主交互|30|0%|0%|0/30|

以上基于 4 步中文 SFT 模型，单轮 40 token，整局 80 token。约束提高 JSON 合法率 100 个百分点，未提高任务完成率。独立目录任务的 200 步 SFT 与再训练 4 步 RLVR 都是 5/12。后者工具选择、JSON、Schema 均为 100%，不代表理解观察。两个实验的任务和训练量不同。

```bash
suite=zh/agent/test.jsonl
sha=dac2ef9faf9f2e4fa2f3cefcea6e3d4de101be1f69af71ffb70c93259ca32860
python -m scripts.agent_eval "$suite" --mode replay --sha256 "$sha" --report replay.json
for mode in native model constrained generalization; do
  python -m scripts.agent_eval "$suite" --mode "$mode" --sha256 "$sha" --source-dir cold/agent_sft --source-step 4 --reply-budget 40 --episode-budget 80 --report "$mode.json"
done
```

## 指标分母

metrics 和 by_slice 提供 numerator、denominator、sample_count、scope、failures、value。零分母为 null，均值分母为样本数。未生成完整动作的尝试保留在任务和格式分母中。调用精确率按匹配步数除以调用尝试，召回率按必需步骤，F1 使用两倍匹配数除以两种计数之和。选择和参数指标限有必需步骤的任务，依赖指标限含 bind 的任务。自纠限模型格式、工具或参数错误，恢复率限恢复场景。权限、虚假成功、重复和多余调用按全任务计数。未知工具率按调用计数。工具与组合留出只统计指定切片。回放不计算模型 token 吞吐。

普通能力复用 scripts.zh_eval、eval/agent_retention_dev.jsonl 及 --compare-with。11 个场景、12 轮，含复制、反转、提取、知识、简答、流畅性选择、指令、数学、逻辑、精简和对话。训练前后准确率均 0/12，先前正确样本数为 0，条件遗忘率不可计算。流畅性选择题不能替代人工开放式评估。未达到 CAPABILITY_PASS。
