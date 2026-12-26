# 文字模型清单复核与后训练开发记录

**开发已写入工作区，验收状态 BLOCKED。** 按要求暂不运行验证。以下结论限于逐行上游核对、本地静态调用链和开发内容。没有可报告的实测增益。

[第二轮开发记录](llm_recheck_round2.md) 接续第 33、110、111、146、149、180 行，涉及后缀优先补全、偏好合批、蒸馏内存、来源隔离和 CORE 评分。下文的五项与 18 行统计仅指首轮。

[第三轮开发记录](llm_recheck_round3.md) 接续第 38、65、81、94、111、116、125、149 行，涉及长文重叠筛查、候选回答公共前缀、难例采样、SFT 评测裁剪和阶段检查点预检。各轮均按要求暂未执行验证。

[第四轮开发记录](llm_recheck_round4.md) 包含第 112 行双模型文档筛选与 CPT 交接、第 111、141、149、180 行的长回复分块蒸馏、第 58、71 行的过程奖励前缀复用，以及第 10、85、125、132 行的多分片终验读盘优化。各项均未运行验收。

[第五轮开发记录](llm_recheck_round5.md) 涉及偏好训练、跨分词器蒸馏、独立 BPB、原生 chat_rl 和多卡 Muon。前四项按选项启用，多卡 Muon 缓冲调整自动生效。各项均未运行验收。

[第六轮开发记录](llm_recheck_round6.md) 涉及专家路由统计、代码补全采样、CPT 重叠检查和 RLVR、稀疏 SFT、文本教师回复训练的分块投影。含旧断点的兼容说明和暂未执行的验收范围。

[第七轮开发记录](llm_recheck_round7.md) 涉及磁盘样本单遍排序、专家并行采样策略的生命周期、MTP 分块与文档边界、公平采样、CPT 增量覆盖率和持续学习回放分块。未执行验收。

| 原表行号 | 条目数 | 逐项判断 |
|---|---:|---|
| 2–55 | 54 | [基础训练、模型与框架](llm_recheck_02_55.md) |
| 56–110 | 55 | [检索、对齐及训练工具](llm_recheck_56_110.md) |
| 111–164 | 54 | [蒸馏、训练配方与模型实现](llm_recheck_111_164.md) |
| 165–197 | 33 | [分版本训练和微调入口](llm_recheck_165_197.md) |

196 条记录中，18 行提供了本次五项开发所用的思路或风险线索，多个项目共用同一改动。下表按工作表行号列出。其余条目在分表中说明已有能力、候选条件、架构差异、证据不足或暂缓原因。分表引用的 Git 短码标识文件内容，不能当成可切换的仓库提交。未将第三方源码或依赖并入本地，也未调查每个外部权重的再分发许可。

| 开发项 | 相关原行 | 使用范围和默认行为 |
|---|---|---|
| 冻结参考分数复用 | 19、82、94 | `scripts.chat_dpo` 的 `--reference-cache-size N` 按每个 rank 保留的单侧回答数计，0 关闭。仅离线 DPO/IPO。 |
| 动作位置投影 | 5、8、25、50、78、89、180 | `scripts.rlvr_train` 的 `--rlvr-active-only` 默认关闭。按已有动作标签保留终止符和多轮动作，提示与工具观察仍参与上下文计算。 |
| 分块评测 | 5、51、141、149、176、177、180 | `scripts.chat_sft` 的 `--sft-eval-chunk-size N` 限制每次词表投影的有效位置数，0 走原密集投影。验证和终测共用，独立于训练分块。 |
| 在线蒸馏 | 111 | 已用多候选的单机在线蒸馏自动合并候选损失回读。默认单候选仍不预评分。 |
| 优化器恢复与回滚 | 134、164 | CPUAdamW 自动检查主权重。阶段训练恢复和 continual 回滚统一汇报各 rank 的本地失败。 |

**选择开关的依据**　近期重复访问同一回答时才有缓存命中的机会。仅遍历一遍的数据不建议开启。有效动作远少于提示和观察时值得对照动作投影。验证因词表 logits 峰值受限时值得对照分块。未测定推荐容量与块长，旧任务不自动启用这三项。

## 开发前基线与计划

本轮按用户要求先开发，暂不执行验证。已阅读 [防复发规范](../regression-audit-policy.md) 以及调用链、模型绕过、非模型逻辑、测试报告、优化复核和两份 12 月 13 日记录，旧的测量结果不计入本轮。

- 基线是 `main@969605f505095606950f5ed4fa35be52d92606be`，与本地 `github/main` 双向差异为 0 个提交。开始时 66 个已修改文件、106 个未跟踪条目（含目录），无暂存。注意力、训练、恢复与实验均已有在途修改，特别保留 `chat_sft.py` 原有学习率检查。未清理工作区、改写权重或复用旧实验输出。
- 只读查看 WSL2 Ubuntu 24.04.1、Linux 6.18.58.1、系统 Python 3.12.3，仓内 .python-version 为 3.10。可用 nanochat-fa2-cu128 环境安装元数据为 Torch 2.9.1+cu128、CUDA runtime 12.8.90、Triton 3.5.1、NumPy 1.26.4、pytest 8.4.2。另有 Torch 2.11.0+cu126 环境。可见 RTX 4060 Ti，驱动 621.47。未导入项目或启动 Python 验证。
- 本次只读源为“开源训练项目”A1:F197，首行为列名，无公式。文件 SHA-256 为 `0a4c0b2efa8a40dc3eeb1034146d3aadb0bf4065357faecdcf3c9536454ea311`。旧 [目录](../../research/catalog.json) 文件摘要不同，本次逐行读取的六列文本与其 196 条记录相符。表内 77 个链接中存在错位，例如 B2 的 nanoGPT 链到 Qwen4，B19 的 TRL 链到 Llama Cookbook。以项目名、厂商、描述重新定位。重复系列与多规格保留原行，未执行表中命令。

### 目标、实际路径和预计文件

下列重复工作或缺失检查来自源码阅读。减少运行时间、降低峰值、数值等价和恢复正确性均为待验假设。

1. **离线偏好训练**。第 19、82、94 行 [TRL](https://github.com/huggingface/trl/blob/main/trl/trainer/dpo_trainer.py) 和 [Open-Instruct](https://github.com/allenai/open-instruct/blob/main/open_instruct/dpo_utils.py#L407) 复用参考分数。`scripts/chat_dpo.py` → `scripts/stage_train.py` 冻结独立参考模型 → 训练、`sampling.draw` 难例选择和 `eval/stage_metrics.evaluate_stage` → `nanochat/training_routes/objectives.py` 的 make_objective → completion_logps → preference_loss。当前每侧每次重算。计划增加仅限冻结离线 DPO/IPO 的有界缓存，策略始终重算。禁止样本身份不全、参考模型训练态、在线及专家并行。风险为错用旧分数、内存增长或不一致的集体通信。
2. **动作选择**。第 25、78、89 行的 [先选位置](https://github.com/google-research/bert/blob/master/run_pretraining.py#L243)、[动作掩码](https://github.com/OpenRLHF/OpenRLHF/blob/main/openrlhf/models/actor.py#L280) 和 [稀疏输出条件](https://github.com/PrimeIntellect-ai/prime-rl/blob/main/src/prime_rl/trainer/rl/train.py#L117) 提供不同角度的依据。`scripts/rlvr_train.py` → `scripts/stage_train.py` → backward_group 或 `nanochat/training_routes/policy.py` 的 policy_update → token_logps / `actor_critic.py` → GPT hidden、原生投影、CE、裁剪、KL、反向和归约。普通路径对整段产生词表行，PPO 已选状态但通过设备端布尔掩码。计划把主机已知的有效位置随 stage_prefetch 传输，保留整段因果状态、动作顺序和全词表分母。警惕错一位、观察混入、空动作、不同策略使用不同掩码、缓冲区复用与归一化改变。两项参数接入 `nanochat/training_routes/stage_options.py` 和阶段恢复契约。
3. **SFT 评测**。第 141、177 行 [Mistral 的大词表说明](https://github.com/mistralai/mistral-finetune/blob/main/README.md#L36-L40) 提醒 CE 峰值风险。现有训练分块未覆盖验证与终测。`scripts/training_cli.py` → `scripts/chat_sft.py` → `nanochat/loss_eval.py` 转发至 `eval/loss_eval.py` → evaluate_sft_metrics → 区域、任务、早停及报告。拟在一次主干前向后只对有效标签分块投影，重建原形状得分，避免跨块丢失正文首词和 EOS。风险是 GEMM 形状引起舍入差、峰值转移、早停漂移，需单独记录恢复配置。
4. **CPUAdamW 续训**。第 134、164 行 [xLLM 恢复](https://github.com/ifm-ai/xllm/blob/main/train.py#L154-L208) 和 [minGPT 参数集合](https://github.com/karpathy/minGPT/blob/master/mingpt/model.py#L223) 提供状态对应关系的审查线索。当前 `scripts/stage_train.py` 读取分片或 `continual.py` 回滚 → `nanochat/training_routes/stage_optimizer.py` 的 CPUAdamW.load_state_dict 会 pop 输入，低精度缺主权重时无检查，逐个 copy_ 可广播或部分写入。计划先检查再写入，保留纯 FP32 无副本格式，防止单 rank 失败后其他 rank 继续训练。

5. **在线蒸馏候选比较**。第 111 行 [MiniLLM 回复段评分](https://github.com/microsoft/LMOps/blob/main/minillm/minillm/losses.py#L126) 引出对本地多候选路径的检查。区分上游批量目标和本地改动。`scripts/stage_train.py` 的 sample → `nanochat/training_routes/conditional_kd.py` 的 sample_candidates → make_objective。已限制单进程，最多 16 个候选。现有 Python max 对每个标量调用 item，中途 NaN 有被掩盖的风险。计划保留生成次序、前向次数与同分首选规则，只合并标量回读，非有限时拒绝该步。后续需检查单候选、同分、不同位置的 NaN/Inf、RNG 和实际同步次数。不改多 rank 难例采样器。

### 开发中补充的风险与处置计划

- SFT 专家并行的 `partition_experts` 会让前向进入 `experts.dispatch_ranks`。不同 rank 的尾批耗尽或全掩码时，当前条件允许一个 rank 跳过前向、另一个进入 all-to-all。使用已有的批次输入同步，在调用模型前检查专家并行各 rank 是否都需前向，分歧时整体报错。普通数据并行保留不等长输入。后续分别覆盖缺批、无监督、输入异常和一致非空。
- 阶段续训读取分片、恢复优化器、采样器和 RNG 是连续的本地操作。只在主权重预检内同步，不能覆盖更早或更晚的异常。计划复用 `nanochat/checkpoint_manager.py` 的 optimizer_restore_guard 包住完整本地恢复区间，`actor_critic.py` 的 critic 检查改为本地检查再统一汇报，避免嵌套通信。后续注入坏分片、坏 critic 和坏 RNG，检查所有 rank 退出。
- 缓存须关注模型重载和非有限参考分数。GPT 的 `_cache_owner` 随权重加载或重新训练更换。计划按该标识失效，防止复用错误分数。DPO 的无穷大正 margin 可能产生有限零损失，需沿 `stage_objectives.dpo_margin_loss` 将无效值传递给已有的分布式有限性检查，并补充极值用例。

### 延后执行的验收计划

接续静态审查发现，`training_routes/continual.py` 的内存回滚还另存一份主权重列表。仓内只有 CPUAdamW 使用该属性。模型先恢复后，纯 FP32 可由模型取回，低精度由优化器载入显式副本。计划去除该旁路写入，沿用恢复守卫。此变化涉及 BASE、SFT 和阶段训练的可选 continual 回滚，须检查重试、权重与动量、梯度和专家待处理计数。仅影响当前进程的临时备份布局。扩展 `tests/test_completion_training.py`、`tests/test_policy_algorithms.py`、`tests/test_sft_trajectory.py` 的参数组合，保留原验收条件和原有案例。

拟新增 `tests/test_post_training_optimizations.py`。在 WSL 做独立密集参考与新路径 A/B，比较有效位置、投影行数、CE、BPB、EOS、正文首词、分区、DPO/IPO margin、逐动作 logp、KL、梯度与范数、AdamW 实际更新和多步状态。覆盖非连续、空、单元素、尾块、同输入不同掩码、工具间隔、极端值和非有限值。覆盖旧配置加载、开关冲突、主权重缺失/错形/错序、异常后状态、RNG 和中断续训。再跑真实训练入口、既有历史回归和双 rank Gloo/NCCL，记录预取流与 CUDA Graph 行为。固定硬件、词表、数据、dtype、后端、长度、批次和步数，以 CUDA Event、端到端计时比较吞吐、有效 token/s、时间、峰值显存、CPU/GPU 占用。仅有静态分析时不判断收益，不作为发布依据。

## 开发后记录

### 1. 修改摘要

- [stage_options.py](../../nanochat/training_routes/stage_options.py) 的 parse_routes 和 stage_settings 注册两个阶段开关，关闭时不在恢复契约增加字段。[objectives.py](../../nanochat/training_routes/objectives.py) 的 make_objective 按完整主机输入、全部已移位标签、投影起点和 CE 布局缓存单侧参考标量。逐出最久未使用的项，GPT 的权重代际变化时清空，拒绝训练态参考。策略模型每次重算。缓存不进检查点，恢复后冷启动。另在 [stage_objectives.py](../../nanochat/stage_objectives.py) 的 dpo_margin_loss 让非有限 margin 产生非有限损失。共享此函数的 scripts/post_train.py 也会走既有的非有限损失拒绝逻辑，但没有新增缓存选项。
- [rlvr_train.py](../../scripts/rlvr_train.py) 的 backward_group 和 [policy.py](../../nanochat/training_routes/policy.py) 的 policy_update 在普通组训练和多轮更新中传递选择后的标签和位置。动作位置由 action_rows 从主机序列生成，trajectory_plan 通过现有预取通道传给 token_logps。旧策略、当前策略和 KL 参考评分使用相同位置。[actor_critic.py](../../nanochat/training_routes/actor_critic.py) 的 forward 让 PPO 的价值头使用同一位置。奖励、折扣、计数和分母沿用现有定义。普通路径将无效动作和非有限损失送入组失败处理。
- [training_cli.py](../../scripts/training_cli.py)、[chat_sft.py](../../scripts/chat_sft.py) 的校验、恢复、验证循环和 run_final_test 接入评测块长。[loss_eval.py](../../eval/loss_eval.py) 的 _sft_scores 在分块模式只对监督位置计算交叉熵和预测，按原位置还原后再统计。默认只取 EOS 行算准确率的行为保留。evaluate_sft_metrics 先完成输入检查，再通过 _synchronize_eval_error 共享专家并行的前向决策。有效批数不同时，普通数据并行允许部分 rank 无数据，专家并行会共同拒绝前向不一致的批次。没有伪造补齐样本。
- [conditional_kd.py](../../nanochat/training_routes/conditional_kd.py) 的 sample_candidates 仍依次评分，集中回读至多 16 个标量，任何位置的非有限分数都会报错，有限同分选首项。
- [stage_optimizer.py](../../nanochat/training_routes/stage_optimizer.py) 的 CPUAdamW.load_state_dict 验证全部主权重后再恢复，检查数目、布局、形状、类型、有限性和舍入后是否与模型一致。无主权重的纯 FP32 分片从已恢复模型同步，低精度分片缺失主权重直接拒绝。不会从调用方字典移除字段。[stage_train.py](../../scripts/stage_train.py) 复用 optimizer_restore_guard 汇报恢复失败，critic 的 restore_critic 只在本地检查。[continual.py](../../nanochat/training_routes/continual.py) 的 step 按模型、优化器、梯度和专家计数恢复，移除临时快照的重复主权重列表和直接写入。
- 新增 [定向回归](../../tests/test_post_training_optimizations.py)。扩展 [偏好训练](../../tests/test_completion_training.py)、[策略训练](../../tests/test_policy_algorithms.py) 和 [SFT 真实入口](../../tests/test_sft_trajectory.py) 用例。没有执行这些用例。

### 2. 影响范围和兼容性

完整调用链见前文。只涉及既有训练、评测和恢复路径，不改 GPT 参数形状、推理 KV、生成采样、训练集、词表、外部服务或磁盘上已有产物。任一阶段显式启用的新配置需与续训契约匹配。SFT 未显式传块长时沿用保存值，旧配置按 0 处理。切换投影形状可能改变浮点舍入、近似并列的 argmax、验证分数和早停轨迹，跨设置比较需重跑基线。阶段级参考模型必须在缓存生命周期内固定，只支持标准冻结和加载流程，不支持手动原位修改其参数。

### 3. 九类历史风险

| 类别 | 关联与静态处置 | 待验范围 | 结果 |
|---|---|---|---|
| CUDA 生命周期 | 动作索引随已有 Transfer 走相同的流等待与记录，缓存不持有整段输出 | 多微批预取、图捕获、缓存失效 | 未验证 |
| 数值稳定性 | 低精度 CE 提升到 FP32，拒绝非有限 margin、候选和主权重 | FP16/BF16/FP32、极值和所有梯度 | 未验证 |
| 各阶段训练 | 沿用已有监督定义、组分母与早停，覆盖可选 BASE/SFT 回滚 | 空监督、不同有效长度、KL 和多步实际更新 | 未验证 |
| 采样与上下文 | 不改采样器，保留完整输入，只选择已移位动作行 | 单动作、EOS、观察间隔、候选顺序、RNG | 未验证 |
| KV 与注意力 | 未改 KV 读写、缓存页或后端选择，沿用 GPT 权重代际标志 | 只需关联回归，未做 KV 专项 | 未验证 |
| 恢复与完整性 | 主权重与载入模型对照，恢复失败按 rank 汇报，配置入契约 | 旧分片、坏分片、连续与中断恢复、回滚重试 | 未验证 |
| 数据与分词 | 不改语料、去重和编码，标签由同一序列提取 | 多轮掩码、文档界线、区域、任务统计 | 未验证 |
| 分布式与优化器 | 限制参考缓存范围，专家前向分歧提前拒绝，恢复区间共享失败 | Gloo 和 NCCL、空 rank、真实专家交换 | 未验证 |
| 性能与质量 | 限制缓存条数与投影行数，合并多候选标量读取 | 端到端 A/B、峰值、额外转换和同步 | 未验证 |

### 4. 新发现问题和代价

以下是源码可见的风险与拟定级别，均未通过运行复现。

| 编号 | 级别 | 风险及处理 | 回归重点 |
|---|---|---|---|
| 01 | P0 | 专家并行一侧跳过主干可能使 all-to-all 与错误收集错序。现于输入同步时检查。 | 尾批提前耗尽和全掩码，普通数据并行对照 |
| 02 | P0 | 主权重缺失或错位及单 rank 恢复异常可破坏精确续训。现预检副本、共享本地恢复失败，失败后中止续训。 | 可广播形状、错序、重复加载、损坏分片、重试后权重和动量 |
| 03 | P1 | 无穷大 DPO 分差可能变成有限零损失，多候选中的 NaN 可能被舍弃。现交由损失检查或显式拒绝。 | 正无穷分差、非首位坏候选、无效动作 |
| 04 | P2 | 分块投影增加选择、kernel 调用和低精度权重重复转换的可能。默认关闭。 | 整批与不同块长的损失、时间、显存和任务报告 |
| 05 | P2 | 缓存占用主机键和设备标量内存。冷启动、低复用率或长序列可能得不偿失。 | 逐出顺序、相同输入不同掩码、重载及引用生命周期 |

### 5. 测试结果

执行过的操作限于 Git 状态和差异读取、WSL 环境清单、Excel XML 读取、上游文件和本地代码查阅、写入代码与文档。验证命令无，运行用例数 0，未进行用例收集，通过、失败、跳过数均无测试报告。未运行 Python、静态检查器、编译、pytest、训练、推理、发布或基准。环境清单见前文，不代表已经在该环境运行。

### 6. 数值正确性

Loss、完整梯度、梯度范数、参数更新、优化器状态、分布式归约、RNG 和检查点恢复均未验证。未以其他轮次的测试结果替代。

### 7. 性能对照

原实现和新实现的吞吐、有效 token/s、峰值显存、耗时、CPU 占用、GPU 利用率及变化百分比均未测量。有效标签数仅能说明可能减少的投影行数，不能换算为整步性能或模型质量增益。

### 8. 最终结论

**BLOCKED**。本轮开发及逐行资料交付完成。按用户要求延后所有运行验收，关键数值、续训、多卡和性能条件尚未满足。未提交、合并或发布。
