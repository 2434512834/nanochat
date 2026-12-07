# nanochat 训练能力扩展 Phase 0 审计

审计对象为本地 `main`，起始提交 `6c42df2`。结论是五个任务的拆分可以落地，建议先批准 Phase 1 的范围与验收口径。当前证据来自代码调用链和既有测试源码。此环境的 `python` 指向不可执行的 WindowsApps 别名，未找到可用的 `py` 或 `uv`，因此训练、测试、离线运行和性能数据均未实跑。下文的 `PARTIAL` 表示已有可复用实现，`MISSING` 表示未发现面向该目标的可用链路，`UNVERIFIED` 表示缺少运行或制品证据。

## 九项能力与复用边界

| 能力 | 状态 | 调用链与缺口 |
| --- | --- | --- |
| DAPT | PARTIAL | [MID](../../scripts/mid/mid_train.py#L413) 冻结并校验本地文本 Parquet，加载 BASE/MID 权重，使用训练分片更新 GPT，再用验证分片算 BPB。具备预算、学习率、早停、Checkpoint 和同任务恢复路径。需补领域语料清单、按领域的独立测试和训练前后对照。 |
| CPT-Mix | PARTIAL | [BASE 配比解析](../../scripts/base/base_train.py#L1535) 已接入[共享加权加载器](../../nanochat/data_loaders/dataloader.py#L724)，目前权重语义为语料整数重复倍数。[MID 训练与验证加载器](../../scripts/mid/mid_train.py#L984) 均传入全 1 权重。需将受审计的配比接入 MID，并定义目标比例、实际有效 token 占比、分阶段切换及恢复语义。 |
| Reasoning SFT | PARTIAL | [ChatML](../../nanochat/protocol/chatml.py) 的 `reasoning_content` 与答案分开存储。[SFT](../../scripts/sft/chat_sft.py#L1334) 按渲染掩码生成训练 targets，真实反传并更新。已有[推理解析与奖励](../../nanochat/post_training/reasoning.py#L65)及[聊天评测](../../tasks/chat_eval.py#L294)。需补任务书八类数据的覆盖证据、独立步骤正确率与泛化评估。 |
| Tool-use SFT | MISSING | [现有消息校验](../../nanochat/protocol/chatml.py#L27)仅接收 system、user、assistant，并拒绝工具字段。需要同一协议贯通样本验证、渲染、掩码、推理、执行和评测。默认遮蔽工具返回，监督调用与最终答复。若实验要监督返回内容，单独标记训练目标。 |
| KD | PARTIAL | [数据构建 CLI](../../data/sft/build_rejection_distillation_sft.py#L18)可把已有候选转为 SFT JSONL。[选择器](../../nanochat/post_training/rejection_distillation.py#L126)消费已有评分。可复用文本训练通道，需接教师生成与身份追踪、实跑验证器和独立对照。可选 logits/hidden-state 路径单独立验收，明确词表对齐、张量映射与损失口径。 |
| Self-Training | PARTIAL | [PRM rollout](../../scripts/prm/freeze_rollouts.py#L19)和 [RL 采样](../../scripts/rl/chat_rl.py#L1211)提供候选生成基础。[拒绝蒸馏](../../nanochat/post_training/rejection_distillation.py#L151)能筛选并构建样本。需串起学生 Checkpoint、候选去重、实际评分、失败审计、样本版本和回灌后的独立评测。通用流程的验收应覆盖无候选通过时的行为。 |
| Continual Learning | PARTIAL | [MID](../../scripts/mid/mid_train.py#L532)及 [SFT](../../scripts/sft/chat_sft.py#L821)提供权重继承、训练与恢复，SFT 已有新旧样本混合的底层能力。未发现所需的持久化预算回放库、固定基线能力门禁及晋升/回滚工作流。分清新数据启动的新训练与同数据原地恢复。 |
| Safety Alignment | PARTIAL | [SFT](../../scripts/sft/chat_sft.py#L1992)、[DPO](../../scripts/preference/chat_dpo.py#L1107)和 [RM](../../scripts/preference/chat_rm.py#L563)具备可复用优化路径。未发现完整安全数据、版本化判分规则、风险请求处理与正常请求误拒率的联合验收链。数据安全审计覆盖的是输入语料质量，需要单独评估生成行为。 |
| Calibration | PARTIAL | [PRM 评测](../../tasks/prm/prm_eval.py#L25)已有步骤级 ECE 与 Brier，[RL 采样](../../scripts/rl/chat_rl.py#L1211)可取采样 logprob。答题正确概率、独立校准拟合与测试、风险覆盖率及主动拒答验收仍需建设。首先定义任务成功标签与原始分数，锁定参数后再评估独立测试集。 |

## 训练链路核对

| 检查 | 仓库证据与验收缺口 |
| --- | --- |
| 1. 真实入口 | BASE、MID、SFT、DPO、RM、PRM、RL 均有脚本入口。Tokenizer 训练和复用入口分别位于 `scripts/tokenizer/tok_train.py` 和 `reuse_tokenizer.py`。 |
| 2. 数据读取 | MID 读取经过指纹绑定的文本 Parquet。SFT 支持本地数据、显式 train/val mixture 和数据插件。候选、工具、回放及可靠性数据仍需各自的端到端来源契约。 |
| 3. 训练 Loss | BASE/MID 使用语言模型目标，SFT 移位后对掩码为零的 targets 置 `-1`。[SFT 掩码应用](../../scripts/sft/chat_sft.py#L1433)和[模型 Loss 测试](../../tests/model/test_gpt_loss.py)可作扩展基线。新协议的掩码、终止符、数值正确性须新增验收。 |
| 4. 参数更新 | [BASE](../../scripts/base/base_train.py#L3914)、[MID](../../scripts/mid/mid_train.py#L1240)、[SFT](../../scripts/sft/chat_sft.py#L1992)、[DPO](../../scripts/preference/chat_dpo.py#L1107)、[RM](../../scripts/preference/chat_rm.py#L563)、[PRM](../../scripts/prm/chat_prm.py#L429)、[RL](../../scripts/rl/chat_rl.py#L2315)可追踪反传及后续优化器调用。各新能力的参数变化与数值有限性仍为 `UNVERIFIED`。 |
| 5. 验证集 | MID 有独立 val loader 和 BPB，SFT mixture 要求非空 val，插件有[分割重叠检查](../../tasks/data_plugin.py#L204)。新数据应验证跨来源和跨派生样本隔离。 |
| 6. 独立测试集 | [聊天评测](../../tasks/chat_eval.py#L77)已有多个 test 任务，[BASE BPB](../../tasks/base/base_eval.py#L514)使用 train/val。尚无覆盖九项能力、同时与训练、选模和校准隔离的测试清单。 |
| 7. Checkpoint | [统一管理器](../../nanochat/runtime/checkpoint_manager.py#L1955)提供数值存档及摘要校验，另有 DCP 存档与离线 materialize。优先复用现有身份和文件格式。 |
| 8. 断点恢复 | MID 校验数据指纹、权重、游标、优化器、训练计划及精度，SFT 有对应契约。MID/SFT 的 FP16 精确恢复已有明确限制，新增阶段须显式声明支持矩阵，精确恢复不能通过更换数据实现。 |
| 9. 离线执行 | 本地 Parquet/JSONL 路径及既有离线 BASE 测试源码可复用。新增能力在预置制品后断网运行，以及外部工具异常时的行为为 `UNVERIFIED`。 |
| 10. 端到端 | 源码包含[离线 BASE 恢复及 CPU BASE→SFT→RL](../../tests/integration/test_authenticated_base_resume.py#L227)与[CUDA 更新、存档、重载推理](../../tests/integration/test_cuda_regression_gate.py#L53)。这些测试的本次结果以及五个新增闭环均为 `UNVERIFIED`。 |

## 开发前需冻结的验收口径

1. **先锁定评测资产与阈值。** 从 Phase 1 起冻结父 Checkpoint、Tokenizer 指纹、训练/验证/测试清单和评测配置，并复用[评测制品身份及 SHA256 校验](../../tasks/eval_artifacts.py#L38)。同源派生样本按来源分组切分。明确领域改善的最小幅度、通用能力允许的最大退化、样本量及比较规则。Calibration 的拟合集与最终测试集需独立。
2. **定义 Phase 1 的权重及恢复语义。** 第一版可沿用整数重复并记录实际有效 token 占比。若验收要求精确或近似 token 比例，应先定义误差和验证窗口。阶段配置、切换位置和采样状态应纳入恢复契约。对无混合配置的 MID 保留原加载路径，实测旧 Checkpoint 兼容性。用相同父模型、预算和评测套件比较通用基线、纯领域训练和领域混合。
3. **给端到端验收设两档。** 小规模真实更新负责验证数据、Loss、参数、Checkpoint、恢复和报告。正式验收使用指定资产、训练预算、独立测试与回归阈值。校准后处理以固定测试集上的校准质量及风险覆盖表现验收，教师候选生成和工具执行以实际下游闭环验收。
4. **固定环境和性能基线。** 用可运行的项目依赖环境执行 CPU/CUDA 测试，保存吞吐、显存峰值、有限梯度、Checkpoint 重载和恢复游标结果。[BF16 A/B 脚本](../../scripts/base/bf16_linear_ab.py)与 [BPB 实现](../../tasks/loss_eval.py#L53)可复用。分布式 BPB 槽位统计用各 rank 输入有效长度不同的案例核对，并区分每 rank 等形下的总槽位与实际有效 token。

Phase 0 提交此报告供人工确认。建议批准的首批范围为 MID 继续预训练配比、领域/通用固定评测及兼容性验证。后续四个阶段仍需各自的数据、运行和指标证据。
