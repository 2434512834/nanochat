# 通用文字训练实验与回归审计

## 修改前记录

分支 main，HEAD 与 origin/main 均为 b694536219f6bd20b65bc541037a6080f365a6e1。保留已有未提交改动和旧实验结果。参照 regression-audit-policy.md、gate_binding_validation.md、research_modules_validation.md 与 flash_validation.md。上一轮专项模型在外部中文开发集得分为 0/15 和 0/84。附件中的 72.40% 是符号任务结果，不作为本次验收阈值。

- 影响链为架构参数 → GPTConfig 绑定 → 初始化和前向 → 优化器、FLOPs、KV 与恢复。新增能力均应可单独关闭，旧配置摘要、默认行为和推理接口保持不变。
- 训练链为问题与证据片段对齐 → 只在有效因果窗口内监督 → 交叉熵与辅助项 → 生成、干扰和保留测试。关注未来信息、跨文档泄漏、空标签、计算图和分组切分。评测不提供证据。
- 采样链为在线候选、RLVR 多轮、预算退出、联合奖励、梯度与状态绑定。关注路由偏置重置、输入和标签错位、错误答案得分。
- 计划先在指定云端复现缺陷，再跑定向回归、梯度和实际更新、KV 一致性和真实入口对照。报告区分单卡实验、系统能力与未测规模。

第二阶段预案。旧学生在四位工号上用 CE 或整段证据都只完成 2/128 对。整段证据只监督答案首个预测位置，可能无法区分后续数字。增加可选 copy 模式，限制为来源 token 和完整答案逐个相同，监督每个预测位置，排除结束符。风险是读到未来、错位、无来源行被错误监督和小样本过拟合。计划验证因果边界、错误来源拒绝、等预算对照和独立种子扩大训练样本的实验。首次测试结果已被用于提出假设，后续同题结果仅作探索。

## 1. 修改摘要

基于用户提供的 nanochat_text_lab_v2.zip（SHA-256 `6bf87d8d0f02a956234b6a92cae72ba2f972e32f46bec86ac6b440688330ef51`）和工程报告，核对包内清单后按当前工作区合并。补丁与已有改动有冲突，保留原残差门计数和旧配置兼容逻辑，未整包覆盖。新增功能均为可选项。完整命令见[实验指南](text_lab.md)。

- 在 `gpt.py`、`attention_common.py`、`model_config.py`、`model_stats.py` 和 `training_routes/architecture.py` 增加 TokenRefinement、深度初始化与注意力输出门。共享矩阵只存一次，执行多次按次数计 FLOPs。区分深度初始化与跨层残差。
- 在 `scripts/model_scale.py`、`research_modules.py`、`launch_text.py` 和 `runs/text_lab.json` 接入独立消融和训练入口。A800 实跑，其余卡复用 Python 分派，未在其他硬件上实跑。
- 在 `training_routes/evidence*.py`、`data/evidence_*.py`、`scripts/evidence_train.py` 实现带证据的监督与单卡恢复。在 `scripts/paired_eval.py` 与 `experiments/text_lab` 分离采集、打分、符号对照和参数预估。具体源码、配方和测试清单见归档内 `lab-out/source.sha256`。
- 在 `nanochat/rollout`、`training_routes/{policy,stage_options}.py`、`scripts/{stage_train,online_pair}.py` 修复多轮上限和增加奖励及采样选项。

## 2. 影响范围

主干参数经解析、配置摘要、初始化、训练、优化器与检查点进入全序列和 KV 增量推理。默认关闭的新选项不改变旧摘要。证据路径限定 eager 单进程原生稠密 MHA/GQA。训练时将字符区间转成 Link，GPT 经 Block 读取当前层实际投影后的 Q/K，按 GQA 头映射、因果窗口与连续文档片段求 FP32 对数概率。没有持久钩子、再次投影或额外 KV 存储。离线训练不改变现有 BASE、CPT、SFT、DPO 或 RLVR 默认流程。

在线蒸馏与 DPO 可设 `--online-max-tokens` 和 `--online-attempts`，默认 256 和 4，非默认设置写入恢复约束。普通在线奖励 RLVR 可启用 `--verified-bonus-only`，只在验证器满分时叠加奖励。联合策略仍接收分开的各项分数。

## 3. 历史 Bug 防复发检查

| 风险 | 相关性与检查 | 结果 |
|---|---|---|
| CUDA 与生命周期 | 无新增异步流，实卡反向、生成和逐次同步计时 | 单卡通过，跨流压测未执行 |
| 数值 | FP32 梯度对齐、BF16 训练、非有限值检查 | 通过 |
| 训练正确性 | 答案右移、空监督拒绝、真实更新、多轮预算 | 定向通过，全阶段未验 |
| 采样与边界 | 预算耗尽、停止标记、生成长度、无工具采集 | 通过，达到长度上限的答案原样计分 |
| KV 与注意力 | 分块、增量、GQA、文档隔离、窗口、全序列、连续批处理 | 适用测试通过，跳过见下 |
| 恢复与数据 | 数据和词表摘要、训练契约、非评估步中断、重载 | 单进程通过 |
| 数据管线 | UTF-8 拆分、同字多处来源、跨划分泄漏、逐 token 来源 | 通过，自动检查不保证语义去重 |
| 分布式与优化器 | AdamW 恢复、已有矩阵优化器回归 | 单卡通过，证据训练拒绝多进程，多卡未验 |
| 性能与质量 | 参数与计算量、固定输入实卡计时、双问与改写测试 | 有额外开销，存在明显泛化瓶颈 |

## 4. 新发现问题

| 编号 | 问题 | 级别 | 根因 | 措施 | 回归 |
|---|---|---|---|---|---|
| T1 | Qwen4 MoE 首次路由可读到非有限值 | P1 | meta 转空张量后 route_bias 未重新置零 | 初始化明确清零 | 污染为 NaN 后冷启动 |
| T2 | RLVR 输入与标签长度不符，曾为 14 与 22 | P1 | 最后一次动作刚好耗尽预算时还扩展下一轮掩码 | 先判剩余预算 | 交互与脚本两条路径 |
| T3 | 失败样本有机会得到学习奖励 | P2 | 原奖励允许非满分叠加 | 提供严格模式并限制使用阶段 | 部分分数、成功、联合审计与旧配置 |
| T4 | 工号换措辞后准确率下降 | P1 质量 | 模板依赖明显，确切因果尚未定位 | 按题型单列，禁止据此推荐替换正式模型 | 独立姓名、改写、配对集，仍未解决 |

## 5. 测试结果

用户指定云端 Linux 代替本机 WSL。A800 80GB PCIe，CUDA 12.8，PyTorch 2.9.1+cu128，Python 3.11.10。以下为三组不同文件，合计 706 项，705 通过、0 失败、1 跳过。另有 26 个子测试通过。回归按迭代分批执行，不代表最终快照的全仓一次性测试。

```bash
python -m pytest -q -rsf tests/test_rollout_budget_contract.py tests/test_text_evidence.py tests/test_text_refine_entry.py tests/test_text_refinement.py tests/test_text_route_init.py tests/test_verified_bonus_only.py tests/test_text_lab_routes.py experiments/text_lab/benchmark/test_bench.py tests/test_evidence_training.py
NANOCHAT_OFFLINE=1 python -m pytest -q -rsf tests/test_ffn_registry.py tests/test_research_modules.py tests/test_model_config.py tests/test_model_optimization_config.py tests/test_text_profiles.py tests/test_expert_upgrade.py tests/test_moe_grouped.py tests/test_gate_ablation.py tests/test_recurrent_kv_stats.py tests/test_rotary_modules.py tests/test_matrix_optimizer.py tests/test_training_cycle.py tests/test_online_reward.py tests/test_upgrade_paths.py tests/test_stage_training.py tests/test_checkpoint_manager.py tests/test_chat_rl_rollout.py tests/test_base_four_step_resume.py tests/test_launch_text.py
NANOCHAT_OFFLINE=1 python -m pytest -q -rsf tests/test_attention_fallback.py tests/test_kv_cache_gpt.py tests/test_fa2_train.py tests/test_attention_dropout.py tests/test_continuous_batch.py tests/test_engine.py tests/test_optimizer_numeric_audit.py tests/test_optimizer_gradient_policy.py tests/test_runtime_consistency.py tests/test_text_runtime_guards.py tests/test_update_diagnostics.py tests/test_stage_graph.py tests/test_full_sequence.py tests/test_context_policy.py tests/test_text_integrity.py
```

首组 37 通过，第二组 288 通过，第三组 380 通过、1 跳过。跳过项为 `test_attention_fallback.py:148`，该分支只接受 BF16 FA3。另有一条 Inductor TF32 性能提示。修复前 T1/T2 三例均失败。末轮复验下列重叠文件 290 通过、1 同项跳过，入口 34 通过，均不重复计数。最终 41 份代码、测试及配方文件跨端 SHA-256 匹配。

```bash
NANOCHAT_OFFLINE=1 python -m pytest -q -rsf tests/test_research_modules.py tests/test_model_config.py tests/test_model_optimization_config.py tests/test_text_profiles.py tests/test_attention_fallback.py tests/test_kv_cache_gpt.py tests/test_fa2_train.py tests/test_update_diagnostics.py tests/test_ffn_registry.py tests/test_checkpoint_manager.py tests/test_gate_ablation.py tests/test_moe_grouped.py tests/test_matrix_optimizer.py
bash runs/A800.sh evidence --help
python -m pytest -q -rsf tests/test_launch_text.py
```

实际 BASE 入口分两批使用 `bash runs/A800.sh ablation lab-out/grid.json --output lab-out/grid --execute` 和对应的 gate 配方，跑完再用 `--resume-grid` 检查。7+2 个任务含重复基线，共 8 个配置。每次 3 步，768 输入、630 监督 token，基线 6,553,642 参数，四种额外投影和输出门各 7,077,930。BPB 在 1.884471 至 1.884477 之间，只能确认链路可用。合并后的配方执行过 `--estimate`。附件另有 30 个预览、6 个规模估算，均未视作实训。

## 6. 数值正确性

- 固定 CPU FP32 批次，通用辅助损失与符号参考实现前向及 28 个梯度张量对齐。新增投影和输出门有非零更新，分块 KV 与完整前向一致。
- 中文 seed 42 第 480 步记录的最后一个训练批次，plain 的 CE 为 0.95266，裁剪前梯度范数 0.82663。links 的 CE 为 0.00655，辅助项 0.00554，权重 0.5，梯度范数 0.01667。测试使用开发集选步，训练损失低不代表泛化更好。
- A800 同种子 links 在第 157 步中断，恢复到 480 步后，全部权重、AdamW 状态、开发集曲线和训练契约与连续训练精确一致。逐步独立采样，禁用 dropout，此结论不覆盖随机算子、多卡与异步数据加载器。

### 任务与外推范围

附件符号任务在云端 CPU 复跑 39 次，共 10,800 次更新。相同 256 对、3 个种子，第 240 步 plain 双问全对 0.52%，target 18.10%，links 72.40%。links 延长至 480 步降至 56.25%。中间插入干扰时从 43.36% 降至 33.72%，末尾添加干扰时从 43.10% 降至 31.77%。参考实现和原生训练分开复验。

原生中文小模型训练 2,400 条，开发 256 条，测试 512 条。A 至 H 表示实体，答案为单个数字或问号。训练、开发、测试按无序实体对隔离。每个条件用 42、137、2026 三个种子，各训练 480 步，每 80 步评估。下表合计重复测量，同一组题在三个种子中重复，不能当成独立题目。

| 策略 | 直接问法 /768 | 改写 /768 | 单题 /1,536 | 双问全对 /768 | 双问率 |
|---|---:|---:|---:|---:|---:|
| 仅 CE | 247 | 160 | 407 | 29 | 3.78% |
| 末层来源 | 470 | 349 | 819 | 222 | 28.91% |
| 首末层证据 | 570 | 484 | 1,054 | 341 | 44.40% |
| 首末层证据，余弦衰减 | 543 | 467 | 1,010 | 301 | 39.19% |

再用已有 6 层宽 768 的 SwiGLU 残差门学生，来源为 `varied-run/chatsft_checkpoints/trial-64366c90850f-E_swiglu_add_gate-seed137` 第 1200 步，检查点 ID `3e7a3efc865445ba80e9b62b511f963a`。使用生成的中文姓名和四位工号，划分之间姓氏不重叠，含变更和未知。各组均从同一来源重新开始，模型种子 42、学习率 0.0001、批量 16、最多新生成 10 token。staff 数据种子 21437，3,200 条、400 步、每 100 步评估。rich 数据种子 91382，32,000 条、1,200 步、每 200 步评估。两组的样本、测试题与更新量同时变动，只在组内做直接对照。

| 模型 | 开发集选步 | 工号 /256 | 工号双问 /128 | 新问法 /64 | 额外中文题 /1,000 | 额外双问 /500 |
|---|---:|---:|---:|---:|---:|---:|
| 原学生 | 1200 | — | — | — | 24 | 0 |
| staff plain | 400 | 80 | 2 | 21 | 154 | 5 |
| staff links | 400 | 83 | 2 | 21 | 159 | 2 |
| staff copy | 200 | 88 | 5 | 24 | 155 | 4 |
| rich plain | 1200 | 178 | 59 | 46 | 155 | 6 |
| rich links | 1000 | 155 | 61 | 1 | 170 | 5 |
| rich copy | 1000 | 161 | 61 | 8 | 139 | 3 |

额外题用种子 81345，5 个题族各 100 对，单次无工具生成，评测器独立重算 7 份回答并核验协议和学生检查点。rich links 的 170 题分别为绑定 73、两跳 32、缺失 65、JSON 修订 0、库存 0。单题计数上升可能包含格式适应和猜中。工号任务上第二阶段两种辅助方法对换问法的适应性都远低于普通微调。试验中已查看这些题的汇总，不作为新盲测。没有接入商业模型，无法给出 GPT 或 Claude 的相对能力分数。

## 7. 性能对照

同卡等待回归和配对生成结束后，使用归档中的 `TORCHDYNAMO_DISABLE=1 NANOCHAT_OFFLINE=1 python lab_prof.py`。原生 3 层 FP32，批量 32，固定学习率，交替先后顺序，每组 4 个种子，预热 20 步后计时 100 步，取中位数。含采样、组批、更新、每步 CUDA 同步，不含验证、保存与初始化。输入去掉右侧补齐，监督量含回答终止标记。

| 指标 | plain | links | 变化 |
|---|---:|---:|---:|
| 有效输入 token/s | 117,592 | 82,282 | −30.0% |
| 有效监督 token/s | 3,855 | 2,697 | −30.0% |
| 峰值分配 MiB | 93.90 | 95.18 | +1.4% |
| 100 步秒数 | 1.660 | 2.373 | +42.9% |

这组数字只衡量辅助监督在该小模型上的成本。copy、输出门和共享矩阵在正式规模的吞吐、显存、长上下文性能均未验证。

## 8. 最终结论

本轮工程状态 **PASS WITH LIMITATIONS**。默认关闭的研究组件、单卡训练、恢复和评测可复验。保留 plain 对照与原正式默认设置。首末层监督适合继续作为小型绑定任务的研究选项。优先扩大跨模板、反事实与两跳数据覆盖，同时在冻结的新题上检查正确率、成对一致性和旧能力保留。

正式通用能力验收 **BLOCKED**。上一轮[外部内核和训练验收](flash_validation.md)的工具沙箱命名空间限制、真实阶段语料和全流程验收仍未解决。本轮未重跑全仓、多机、其他显卡和商业模型对照，未替换或发布正式权重。云端保留实验与检查点，实验结束时 /hy-tmp 剩余约 3.9 GiB，扩大训练前需要额外空间。

[下载云端结果归档](../outputs/text-lab-a800.tar.gz)。包含公开题、生成回答、评分、训练曲线、对照、测试日志、计时脚本和源码摘要。排除权重、私人语料和评测标准答案。重算评分需按指南重建同种子的题库。

归档 SHA-256 为 `108a9ae5fb501c746715d0b9458a715a22d85bff287d488d77220193b854aaef`。
