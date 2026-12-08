# 单卡 Dense 能力建设审计

本地 `main` 和 `origin/main` 指向 `a09a2ce`。实施工作区基于 `15d6e4b`，并带有已存在的未提交改动。以下状态区分实现、诊断证据及模型能力证据。

| 优先级 | 模块与证据 | 决策与验收 |
| --- | --- | --- |
| P0 | [BASE 混合配置](../../nanochat/data_loaders/base_data_mix.py)的权重表示 shard 出现次数。训练端在 checkpoint 中分别记录归因后的目标 Token、未归因及旧游标历史。[SFT 混合](../../tasks/sft_mixture_config.py)支持按预计有效 Token 配比。 | 保持配方与恢复契约。新增配方先比较相同初始化、预算和留出任务，使用实际目标 Token 占比作为证据。单来源小切片不足以验证多领域配比。 |
| P0 | [数据价值](../../nanochat/data_quality/data_value.py)提供文本诊断信号，[对话审计](../../data/sft/audit_dialogue_corpus.py)提供跨来源样本检查。 | 质量分数暂不直接驱动采样，等固定预算 A/B 证明相关收益。保留既有 Parquet 和 manifest。 |
| P0 | [行为评测](../../scripts/evaluation/behavior_eval.py)已有固定题集、逐题判分和 checkpoint 身份。[发布比较](../../nanochat/self_improvement/experiments.py)以指标均值为门禁。 | 补充逐题配对证据，校验题集、推理协议、Tokenizer、评分覆盖和样本数，报告变好和变差的题目数及精确双侧检验。微型回测仅验收流程。 |
| P0 | [规模实验](../../nanochat/runtime/scaling_plan.py)已覆盖固定 Token、固定 FLOPs、多种子、结果证据和曲线拟合。 | 真实规模曲线需要具有冻结目录清单的训练数据，以及独立的多种子矩阵。LCCC 小切片用于回归。比较架构时分别做固定 Token 和固定 FLOPs 实验，两种预算通常无法同时精确匹配。 |
| P1 | [Dense 配置](../../nanochat/model/gpt_config.py)和[显存预测](../../nanochat/memory_report.py)已有结构和资源约束。 | 保持当前默认架构和 13K tokenizer，先用相同评测协议积累小尺度结果，再考虑 GQA、深宽和长上下文消融。 |
| P1 | [RL](../../scripts/rl/chat_rl.py)使用 `rlvr_reinforce_v1`，[蒸馏](../../nanochat/post_training/rejection_distillation.py)已有验证与拒绝采样。 | 保留现有算法。RL、PRM、蒸馏需真实的可验证任务与教师数据。GRPO、PPO 和 Token KL 是单独的实验任务。 |
| P2 | [训练生命周期](lifecycle_deployment_gap_audit.md)已有小样本训练、恢复和原生部署证据。 | 使用现有单卡路径；生产质量、长程稳定性、真实配方收益仍需独立验证。 |

## 行为评测对照

先用 `scripts.evaluation.behavior_eval` 对两个编号 checkpoint 运行同一份冻结题集。新版输出随评测记录 tokenizer 指纹。旧报告可继续用于原有读者，要做配对比较时需要重新生成。

```bash
python -m scripts.evaluation.paired_behavior \
  --baseline /data/eval/base.json --candidate /data/eval/sft.json \
  --suite /data/eval/frozen-suite.jsonl --base-dir /data/nanochat \
  --output /data/eval/paired.json
```

按题目 ID 匹配二元判分。报告保留方向尚未解释的观测差值、两种翻转次数、双侧精确 McNemar 检验及同一报告内的 Holm 校正。误拒率等指标需按其目标方向解读。检验依赖题目对的独立性；同一道题的改写、单个训练种子以及探索性挑选的测试集不能支撑跨种子或跨任务的能力结论。使用 `--base-dir` 会额外核对两个实际 checkpoint 权重及其 tokenizer 身份。

## 本批回测

在云机 RTX 5060 Ti 上，用同一 BF16 推理协议评测先前 LCCC 回测的 BASE 第 4 步与 SFT 第 2 步。使用 13K tokenizer、固定种子和每题最多 12 个生成 Token。独立构造的诊断题集含 6 道精确复制、6 道加法题。两模型在精确复制、推理答案和轨迹格式三个指标均为 0/6，各指标无翻转。样本很少，结果只验收评测链路。

云端相关测试通过 10 项和 5 个子测试。实际权重与 tokenizer 身份核验通过。冻结题集、原始评测和配对 JSON 保存在 `/hy-tmp/nanochat-dense-paired.PW5AVaVO/`。本批没有启动新的训练，未估计数据配方收益或生成规模曲线。
