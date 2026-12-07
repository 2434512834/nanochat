# nanochat 统一训练任务书 Phase 0 审计

审计基线为本地 `main` 的 `6c42df2` 及当前工作区改动，表中的部分能力尚未进入该提交。沿数据读取、运行时、Loss、优化器、Checkpoint 和评测调用链静态核查。本轮未运行训练、评测或测试。早期 RTX 3090 小模型数据单独见[性能基线](PERFORMANCE_AUDIT.md)，其结果不构成本工作区的验收。

结论为可以优化并实施。优先把 Phase 2 定义成现有 SFT 的增量扩展，Phase 3 做成同一 SFT 入口的配置。Phase 1 保留现有 MID 入口和分片配比，先完成独立评测与兼容性验收。RSI 继续独立立项。

## 现有能力与实际路径

`COMPLETE` 表示表内所述窄能力具备完整代码路径，`PARTIAL` 表示任务书目标只覆盖部分，`MISSING` 表示未发现对应路径，`BROKEN` 表示可从代码确认契约缺陷，`UNVERIFIED` 表示缺少当前制品或运行结果。

| 范围 | 状态 | 路径与缺口 |
| --- | --- | --- |
| Tokenizer、BASE | PARTIAL | `tok_train` / `reuse_tokenizer` → Tokenizer 契约。`base_train` → 认证 Parquet、packing、GPT CE、优化器和数值/DCP Checkpoint → BASE BPB/CORE。具备可复用主链，当前正式语料、长训及双卡矩阵为 UNVERIFIED。 |
| MID 静态加权 | COMPLETE | `mid_train --data-mix-config` → `load_base_data_mix` 校验审计训练分片 → DataLoader 实际接收路径及权重 → 配比写入恢复契约和 Checkpoint。权重语义为分片整数倍数。[MID 入口](../../scripts/mid/mid_train.py#L492) |
| Phase 1 完整 CPT/DAPT | PARTIAL | 现有按阶段切换、Checkpoint 继承与 held-out BPB。实际训练 token 分来源计数、独立领域问答资产、跨训练/验证/测试泄漏门禁和效果验收仍缺。[BPB 入口](../../tasks/base/base_eval.py) |
| SFT 静态混合与全局 CE | COMPLETE | `chat_sft` → `build_dataset` 支持样本权重和估算有效 token 权重 → 确定性混合与 packing → ChatML 掩码及求和 CE → 梯度累计与跨 rank 有效 token 归一化。现有单 SFT 入口可直接扩展。[混合配置](../../tasks/sft_mixture_config.py) [训练循环](../../scripts/sft/chat_sft.py#L1966) |
| Phase 2 任务归因、Loss、课程与验证 | PARTIAL | SFT 已有来源统计、数据审计、恢复和整体验证 BPB 早停。未发现贯通 packing 与跨 rank 汇总的任务/监督区域标签、任务损失分母、按任务/区域验证或可恢复的动态课程。跨任务联合选模和指标驱动采样缺失。 |
| Phase 2 推理、工具、安全、复制 | PARTIAL | 推理和答案字段、工具调用及 tool 消息已由 ChatML 接入；`prepare_tool_sft` 构建数据，`run_tool_turn` 执行工具，`behavior_eval` 评分推理、工具和安全。独立的复制/实体/古诗覆盖矩阵、长短及未见分布评测、多轮安全、工具超时和外部适配仍缺。[工具数据](../../data/sft/prepare_tool_sft.py) [行为评测](../../tasks/sft/behavior_eval.py) |
| RM、DPO、PRM、RLVR | PARTIAL | `chat_rm` / `chat_dpo` / `chat_prm` / `chat_rl` 均有数据读取、反传和参数更新路径，并有对应评测。RL 使用 rollout 和任务验证器。现有阶段可作为候选评分或偏好对齐组件，当前所有组合、精度与恢复的完整矩阵为 UNVERIFIED。 |
| Phase 3 专项强化 | PARTIAL | 现有混合配置可提升选定任务比例，SFT 支持权重继承及本地数据。缺复用同一入口的专项配置规范、目标任务验证、回归阈值和冻结策略实验。 |
| Phase 4 文本蒸馏和自训练 | PARTIAL | `distill_verified` → `freeze_rollouts.capture` → `MultiDomainTask` 验证 → 截断/重复筛选 → `rejection_distillation` 输出 SFT JSONL。具备教师/学生身份、采样及数据指纹。缺 RM/PRM 评分执行接入、完整候选淘汰明细、标准候选 ID 和分组泄漏契约。可选 logits/hidden-state 路径 MISSING。[蒸馏入口](../../scripts/data/distill_verified.py) |
| Phase 5 回放及遗忘门禁 | PARTIAL | `build_continual_replay` 按任务/领域选择审核历史行，有行数、字节限制以及基础提示隔离。`continual_gate` 对齐评测并比较指标，产出发布 JSON。缺持久样本库或迭代快照策略、统一晋升和回滚事务、自动覆盖多任务组合。[回放](../../scripts/data/build_continual_replay.py) [门禁](../../scripts/evaluation/continual_gate.py) |
| Phase 6 安全对齐 | PARTIAL | 审核的安全偏好对 → `build_safety_preferences` → 原 DPO → 行为评测。缺统一 SFT 任务级标记、多轮安全用例，以及按来源检查独立测试污染。[偏好数据](../../scripts/data/build_safety_preferences.py) |
| Phase 6 答案校准 | PARTIAL | `score_answers` → 验证器标签和序列置信度 → `calibrate_answers` 在拟合集训练 isotonic → 独立测试 ECE/Brier/NLL/风险覆盖/拒答后准确率。缺强制制品身份、temperature scaling 对照和产品级拒答接入。[校准入口](../../scripts/evaluation/calibrate_answers.py) |

## 优先修正的契约缺陷

1. **P1 `BROKEN` 晋升可基于过期基线。** `continual_gate` 比对两份报告并原子覆盖 `--active`，但写入前没有比较 active 指向的 Checkpoint 和本次 baseline，也没有在晋升点验证 Checkpoint 制品。两次发布可基于同一旧基线依次覆盖。应绑定现行版本、制品摘要和原子更新条件。工作区已有独立的发布事务实现，训练项目可复用其公开契约或抽取中立发布原语，避免再建一套发布状态机。[发布指针](../../scripts/evaluation/continual_gate.py) [发布事务](../../nanochat/self_improvement/releases.py)
2. **P1 `BROKEN` 校准允许未绑定模型。** `read_scores` 用 `row.get` 读取 Checkpoint 和生成协议，拟合与测试同时缺字段时可通过契约比较。`should_answer` 也未接收运行模型和评分协议身份。必须验证两端都有不可变身份，并在使用校准制品时核对。[校准读取与阈值](../../scripts/evaluation/calibrate_answers.py#L12)
3. **P1 工具评测覆盖和 Runtime 不一致。** 行为评测显式配置计算器和单位转换，默认 Runtime 还注册了时间工具。增加共享工具名称契约和冻结的离线评测适配器，并增加调用异常、超时及空结果的独立计数。工具结果使用正确率应由明示依赖结果的用例测量。[评测工具表](../../scripts/evaluation/behavior_eval.py#L49) [Runtime](../../chat/tool_runtime.py#L48)

## 建议修改的实施顺序与文件

| 优先级 | 修改点 | 必要时新增 | 预期验收 |
| --- | --- | --- | --- |
| P1 Phase 1 收尾 | 扩展 `mid_train.py`、共享配比/加载器和 `base_eval.py` 的评测契约 | 独立领域与通用测试清单 | 同父模型、token 预算和评测资产对比通用基线、纯领域与混合。对照旧无配比存档与加权游标恢复，记录实际来源 token 及 BPB。 |
| P1 Phase 2 首批 | 扩展 `tasks/sft_mixture_config.py`、`scripts/sft/chat_sft.py`、ChatML/SFT 数据及 packing 的标签传递。复用 `tasks/sft/sft_audit.py`、数据插件和现有指纹 | 版本化 mixture 样例和任务/区域统计模块 | 权重改变有效 token 分布；跨 rank、跨 microbatch 和 padding 下与参考梯度一致，标签跨 packing 保留；旧配置和旧续训轨迹可对照。 |
| P1 Phase 2 第二批 | 复用 `behavior_eval`、CORE、BPB 和已有验证器，扩展 `tasks/eval_artifacts.py` 的套件汇总契约 | 固定的复制、实体、古诗、多轮安全、未见领域测试清单 | 每任务返回指标、有效分母和失败状态。复制以完整匹配率和未见长度为主；推理分别核对格式、过程、答案和组合成功率。 |
| P2 Phase 3–4 | 专项强化沿用同一个 SFT 入口及配置。补 `distill_verified.py`、`rejection_distillation.py` 的候选身份、评分和审计 | 专项 SFT 配置和说明，必要时新增版本化候选清单 | 固定目标任务和通用回归阈值；从已知父模型真更新，候选全失败时产出可追溯结果。 |
| P2 Phase 5–6 | 扩展回放、发布、`score_answers.py` / `calibrate_answers.py` 和安全评测 | 中立发布契约及安全/校准验收资产 | 发布拒绝过期基线并支持回滚；拟合和测试严格分离；安全同时验收正常请求误拒率与风险处理率。 |

## 任务书应明确的四个决策

1. **注册表是数据身份层。** 统一 `dataset_id/version/split/fingerprint/source/task_type`。MID 与 SFT 保留各自的读取和采样单位。SFT 第一版沿用静态配比，明确记录计划比例和实际有效 token；下一批再加入按步数变化的课程。指标驱动课程排在稳定验证之后，Checkpoint 需记录课程阶段、当前权重和更新依据。
2. **先统计分区 CE，再决定是否改变训练目标。** 基线保持现有全局 token mean。推理、最终答案和工具调用使用监督区域标签；任务和区域是两个维度。若引入任务均值加权，另声明每任务全局分母、空任务处理、任务权重及跨 rank 梯度尺度。采样权重与优化目标权重分开配置，避免改变配比后又被任务 Loss 重复放大。
3. **选模、训练停止和最终验收使用明确分割。** 验证集负责课程、早停和选模；冻结测试集用于发布验收；校准另有拟合集。能力回归指标使用方向、容忍退化、样本量和缺失指标处理规则。专项强化通过预设混合比例、权重继承和共同门禁运行。训练阶段可局部更新数据，原地恢复仍须核对完全一致的训练契约。
4. **分开工程闭环与正式效果验收。** 小规模真实更新检查参数、有限梯度、数据加载、保存和恢复。固定业务资产与训练预算验收能力提升、旧能力退化及性能。对照同硬件、身份、精度、上下文和预算，记录吞吐、显存、BF16 转换、LM Head 梯度以及分布式 BPB 槽位。现有 `loss_eval.py` 已跨 rank 汇总各类计数，当前双 CUDA、多任务梯度和动态恢复结果仍为 UNVERIFIED。

Phase 0 到此结束。后续开发以人工确认的阶段范围为准。
