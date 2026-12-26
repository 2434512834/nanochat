# 统一能力评测

所有命令在 WSL 的项目根目录运行。评测实现、样例和配置都在本目录。旧的 scripts、tasks 和 nanochat 同名模块保留兼容入口。固定题评分见 fixed_scoring.py，上下文探针见 context_probes.py，晋级规则见 promotion.py 和 capabilities.py。

正式运行请参见[严格三阶段评测](STRICT.md)。下方示例用于验证流程，零分门槛不适用于正式选模。

## 使用

```bash
.venv/bin/python -m eval --list
.venv/bin/python -m eval --check --config eval/capabilities.example.json
.venv/bin/python -m eval --config eval/capabilities.example.json \
  --checkpoint-dir "$CKPT" --step "$STEP" --output reports/base.json
.venv/bin/python -m eval --config eval/capabilities.example.json \
  --checkpoint-dir "$NEXT" --step "$NEXT_STEP" --baseline reports/base.json --output reports/next.json
```

检查命令只校验配置与本地数据。运行时将路径和步数变量替换为实际值，每次使用新的报告名。独立评测未达标返回 2。默认 CPU，示例要求上下文至少 2048。代码执行题使用项目的隔离运行环境。

## 模型阶段覆盖

| 阶段 | 训练期验证 | 独立检查点评测 |
|---|---|---|
| BASE | 验证集 BPB，可选 CORE 和生成诊断 | `eval.base_eval` |
| MID / CPT | 目标域与回放验证损失 | `eval.base_eval` 可测普通文本 BPB、CORE 和续写 |
| SFT | 助手目标 BPB，可选对话基准 | `eval.chat_eval`、`eval.reasoning_eval` |
| 蒸馏 | 蒸馏目标验证损失 | 对话模型可用 `eval.chat_eval`、`eval.reasoning_eval` |
| DPO | 偏好准确率、胜率、平局率及偏好间隔 | `eval.chat_eval`、`eval.reasoning_eval` |
| RL | GSM8K pass@k | `eval.chat_eval`、`eval.reasoning_eval` |
| RLVR | 验证器准确率及目标损失，按配置分域或分验证器 | `eval.chat_eval`、`eval.reasoning_eval` |
| 奖励模型 | 留出验证对上的排序与校准指标 | `eval.reward_eval`，使用独立偏好测试对 |

任意训练输出目录可直接传入以下入口。每次使用明确的检查点步数和新报告路径。对话和推理入口使用对话模板。比较阶段前后效果时，应固定题集、模板和生成参数，同时报告各阶段适用的训练目标指标。

```bash
.venv/bin/python -m eval.base_eval --checkpoint-dir "$MID_CKPT" --step "$MID_STEP" \
  --eval bpb --dataset-path "$TEXT_DATA" --split test
.venv/bin/python -m eval.chat_eval --checkpoint-dir "$POST_CKPT" --step "$POST_STEP" \
  --task-name GSM8K --output reports/post-chat.json
.venv/bin/python -m eval.reasoning_eval --checkpoint-dir "$POST_CKPT" --step "$POST_STEP" \
  --corpus-dir "$REASONING_CORPUS" --split dev --output reports/post-reasoning.json
```

`eval.fixed_eval` 和本页的统一能力入口也可用于检查跨阶段的保留能力。正式开发集和终测集仍按 [STRICT.md](STRICT.md) 独立管理。

## 训练晋级

训练清单顶层设置 `"capabilities_file": "eval/capabilities.example.json"`，或直接内嵌 capabilities 对象。新版示例 runs/training_cycle.example.json 已启用。旧清单不设置时沿用原有门槛。路径相对工作目录。

每项必须满足 min_samples、绝对门槛和最大回退限制。准确率使用 floor，max_regression 为 0.05 表示允许下降 5 个百分点。bpb 和 validation_loss 使用 ceiling，回退按各自单位的绝对增加量计算。首次评测建立基线，后续逐项与已通过模型的历史最佳值比较。样本数或协议变化需要重新建立基线。分数不能相互抵消。

新版流水线把逐项结果写入 capabilities-N.json，晋级决定写入 decision-N.json。可选阶段分数不达标时从上一个通过的检查点继续，必选阶段失败则停止。报告缺失、校验错误会中止运行。晋级还需满足原有训练门槛。

## 数据与评测范围

--list 列出 14 类能力的任务标识。示例的 16 个指标用于小规模流程验证，默认准确率下限为零。正式训练前应换成独立留出集，按样本量和基线重新确定门槛。

- language 使用 language_dev.jsonl 的 4 篇文本，统计每 UTF-8 字节比特数和每 token 平均负对数似然。
- fixed 按领域复用 capability_dev.jsonl 的 30 道题。zh_multiturn_dev_v2.jsonl 中 78 条带编号记录按整段全对计分，另 6 道独立题不计入整段分数。模型使用自己的历史回答。
- context 取各位置检索与指定长度任务的最低分。示例只测 2048。不同长度应分别配置并保留短上下文检查。
- 外部数据可用 `.venv/bin/python -m eval.prepare gsm8k input.jsonl eval/local_gsm8k.jsonl` 转换，将输出路径和 SHA-256 填到 fixed 配置。支持部分选择、数值和短答案格式，以及预先规范化的 messages 记录。转换后的本地评分与官方协议可能不同。

## 外部评测结果

SWE-bench Verified、LiveCodeBench、BFCL、真实 Agent 环境或人工盲评等可由独立评测器运行。流水线只读取报告，需在检查候选前准备好文件。以下是格式示意，替换占位符，分数使用 0 到 1 的比例。

```json
{"capabilities":{"swe_bench_verified":{"type":"external","reports":"reports","protocol":"harness-v1","sha256":"<64位小写数据摘要>","min_samples":100,"floor":0.2,"max_regression":0.03}}}
```

文件位置为 reports/swe_bench_verified/<checkpoint_id>.json。

```json
{"checkpoint_id":"<检查点ID>","benchmark":"swe_bench_verified","protocol":"harness-v1","dataset_sha256":"<同一数据摘要>","total":100,"score":0.35}
```

协议标识应固定评测器版本、提示模板、采样策略和计分方式。只使用可信来源。字段匹配检查无法证明外部评测真实执行过。自建修复题、脚本化交互和中文多轮题仅供回归测试，不能用于宣称官方榜单成绩或人工盲评结果。
