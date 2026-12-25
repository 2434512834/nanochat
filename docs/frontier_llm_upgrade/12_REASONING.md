# 推理训练和独立计分

**PARTIAL**。本轮只读核对 `ce3656f` 及工作区入口。以下为后续单卡验收命令和准入建议。本轮未启动冷启动、搜索训练或自改进。覆盖能力矩阵 31 至 45。四类因素必须单独报告，包括模型、解码预算、外部验证和工具。

## 现有链路

| 机制 | 实际入口与边界 | 还需提供的证据 |
|---|---|---|
| 冷启动、多步推理、分解、规划 | `scripts.cold_start.run` 要求有 `sft_resume` 的父模型。经 `nanochat.reasoning.tasks.check_cold` 检查后转为 distill 阶段，交给 `scripts.stage_pipeline.run_pipeline` 和 `scripts.stage_train`。可要求训练和验证均覆盖 decompose、calculate、check、verify、plan、correct、budget、direct | 标签通过不代表步骤有效。用正确结论配错误前提、跳步、错符号及错误顺序，分别考察首错定位和修订 |
| 过程、结果、独立验证 | `read_tasks → accepted → rewards.validate / score`，算术问题另经 `answer_verification`。冷启动检查教师标识、回复预算和独立答案。过程验证仅限已有规则支持的任务 | 复杂科学因果、长程规划和开放结论需独立专家、仿真器或有授权的隐藏验证器。代码任务先通过隔离验收 |
| 搜索、Best-of-N、投票、修订 | `scripts.reasoning_search.generate_batch → nanochat.reasoning.scaling.search → decoder → Engine.generate_steps`。仅向模型提供问题和难度，禁用工具。首个候选温度 0，后续 0.75。限额分摊给候选和修订。投票通常按规范化最后一行，显式共识时使用全文。验证打分有单独预算 | CLI 的 `--ranking first` 在有算术验证时仍优先选已验证候选。测首答必须关闭验证，同时限制为单候选、零修订。输出 agreement 仅是投票占比 |
| 错误修复、拒绝采样、自适应课程 | `scripts.self_improve.mine` 面向训练题收集经独立验证的修订。教师和学生须区分。推理时难度路由看题长、关键词及算式，`scripts.reasoning_curriculum` 单独处理课程 | 课程与推理预算分开消融。样本需要来源、原答、失败原因、修订和独立验证结果，禁止把开发集纠错回流训练 |
| 组合与反事实 | `data.capability_tasks` 有操作次序留出、本轮另有可选事实置换。见 [19_EVALUATION.md](19_EVALUATION.md) | 合成规则、模型答题、闭环多轮分别计分。合成规则从 2,000/2,000 到 312/2,000 不能用作推理模型改善 |

## 未来运行与恢复

在已授权 Linux 工作目录中将环境变量指向有清单的输入。冷启动阶段 JSON 参照 `runs/cold_start.stage.json`，先替换示例路径、训练步数、独立输出和验证门禁，不能直接把示例当作获准计划。每条记录需要 prompt、answer、verifier、response、teacher、skill、budget。提供家族及来源标识，避免同一问题换名跨集。

```bash
python -m pytest -q tests/test_reasoning_search.py tests/test_advanced_reasoning.py \
    tests/test_reasoning_loop.py tests/test_reasoning_protocol.py tests/test_arithmetic_verifier.py
python -m scripts.cold_start --source-dir "$SFT" --source-step "$STEP" \
    --stage "$COLD_STAGE" --run-dir "$COLD_OUT"
run=(python -m scripts.reasoning_search --source-dir "$MODEL" --source-step "$MODEL_STEP" \
    --device cuda --dev "$REASON_DEV" --candidate-metrics --seed 42 --routing fixed)
"${run[@]}" --budget 128 --candidates 1 --refinements 0 --ranking first --verification off
"${run[@]}" --budget 512 --candidates 4 --refinements 0 --ranking vote --verification off
"${run[@]}" --budget 512 --candidates 3 --refinements 1 --ranking latest --verification off
"${run[@]}" --budget 512 --candidates 4 --refinements 0 --ranking verifier \
    --verification off --verifier-head "$HEAD" --verifier-budget "$SCORE_TOKENS"
```

以上四组展示不同测量口径。做等预算归因时补同为 512 的单答，固定候选与采样序列再比较排序器。加入修订改变了原始候选数，不能把与投票组的全部差值归给修订。单独运行 `--verification arithmetic` 的结果列入规则辅助。增大预算时同步记录总输出 token、验证器 token、输入预填充量、延迟和实际 GPU 秒。失败、截断和放弃均留在分母。校准集与开发集分离，`--calibration` 可生成分箱、Brier 和 ECE。开发 CLI 汇总不能代替逐题候选档案。保留原始轨迹后才可做配对显著性检验。

中断冷启动时以相同目录、相同阶段配置重新运行，流水线复核模型及阶段绑定，选择最近已提交的可恢复更新。没有已发布的优化器状态时回到父 SFT，在新目录重跑。搜索只有独立请求，失败按同题同种子重跑并去重。禁止以新策略覆盖旧轨迹。回滚将后续输入指回已验证父模型，保留失败样本和阶段清单。

## 独立证据及门禁

历史 [推理审计](../llm_training_audit/12_REASONING.md) 的单题首答与搜索均为 0/1，不能证明跨域能力。本轮没有新的真实模型成绩。对应测试覆盖候选计费、禁止把参考答案传给生成端、错误步骤、拒绝污染及搜索与投票分离。它们不替代模型验收。

晋级前按题号对齐首答、更多预算、工具、验证器、修订、候选可达上界六栏。候选至少一解属于看答案后的上界。严格多数以全部尝试为分母，未决和失败须保留。报告错转对、对转错、无解、截断及各域负迁移。独立开发集必须满足冻结门禁，按问题家族配对估计改善区间。未证明正收益时保留原路径。冷启动与真实长程任务的质量、预算伸缩和恢复一致性均为 **NOT VERIFIED**。
