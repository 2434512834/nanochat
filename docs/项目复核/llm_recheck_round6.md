# 文字模型清单第六轮开发

## 修改前记录

已读[全仓防复发规范](../regression-audit-policy.md)、相关审计与[原表逐行复核和前五轮开发](llm_recheck_development.md)。本轮起点为 main@969605f505095606950f5ed4fa35be52d92606be，对本地 github/main 为 0/0。Git 默认折叠目录统计 167 个已修改文件、211 个未跟踪条目，无暂存。保护前五轮、当前 GPT 与专家训练、数据管线和其他并行开发，不清理或覆盖已有实验。环境沿用前轮只读记录，WSL2 Linux 6.18.58.1，Ubuntu 24.04.1，Python 3.12，PyTorch 2.9.1+cu128，CUDA 12.8.90，Triton 3.5.1，pytest 8.4.2，RTX 4060 Ti，驱动 621.47。按用户要求先开发，暂不验证。

### 修改目标、现状、路径、风险与验收计划

1. 第 8、136、183、188 行。BASE/SFT/阶段训练与 RL → SparseExperts._record → finish_routing。每层单独归约和多次读回报告。拟按设备与模块顺序合并专家计数通信，保留各层独立的均值、偏置和报告。风险为跨 rank 顺序不同、缺计数、偏置更新、失败重试及空路由。待对照模拟通信、真实 Gloo/NCCL、多步偏置、诊断和重启。
2. 第 33、34、192 行。BASE 数据加载器 → FillMiddle.pretrain，MID/CPT → eligible/transform。反复解码词元、分配切分候选和切片。拟缓存首字节分类，减少临时列表。有限顺序 PSM 的切分用到了随机种子，但未将种子写入数据恢复配置，拟补齐身份约束。风险为 UTF-8 边界、PSM/SPM 比例、缓存范围、旧断点缺字段。待对照原切分、样本内容、随机状态和跨种子续训。
3. 第 38、81、94 行。scripts.cpt_train → stage_train → CorpusWindows → ValidationOverlap。整篇训练文档对每个起点求完整窗口指纹。拟利用相邻窗口的公共片段对不可能命中的区域分组排除，仍按原窗口作最终判断。风险为尾组、跨文档、过滤误差、索引成本和短输入退化。待穷举对照、核对分窗前的泄漏拒绝及峰值。
4. 第 22、25、50、78、89、118 行。RLVR 的简单更新和多轮策略更新均绕开了 GPT 的带标签分块 CE，长回复依然一次投影全部动作。拟从 scripts.rlvr_train、stage_train → training_routes.policy.token_logps 和 ActorCritic.forward → 输出头接入分块和反向重算。保持旧策略、参考和当前策略的动作对齐、温度、PPO 价值预测、KL、序列归一化及更新分母。待测有间断的动作、空动作、旧策略与 PPO、EP 填充、跨 rank 和恢复。
5. 第 20、22、25、141 行。scripts.chat_sft → GPT._sparse_supervised_loss 在稀疏容量内先返回，未使用已有分块限制。拟将分块接在选行之后，保留分区加权、各 reduction、原有容量溢出路径及旧配置的恢复语义。风险为遮挡行占位、空标签、梯度连接、编译和旧断点训练轨迹。待测范围包括稀疏与稠密对照、全空和超容量、累积更新及恢复。
6. 扩展到同一稀疏头的另一条路径。第 20、25、50、141 行。scripts.distill_train → stage_options → configure_memory → objectives.make_objective → GPT 的纯文本教师回复 CE 当前禁止同时选行与分块。拟仅对无在线教师、关闭 CUDA Graph 的文本目标开放组合。风险为有效位置计数、全有效时的密集分支、分块分母、错误启用软目标和恢复漂移。计划覆盖分段、单目标、全有效及空监督，比较梯度与入口中断恢复。

验收计划沿用九类风险项，后续在 WSL 固定版本、设备、精度、种子、初始权重和数据，对照损失、梯度与范数、参数更新、优化器状态、RNG、断点恢复和真实训练入口。同步预热后比较原路径和新路径的耗时、显存、CPU 内存、吞吐及设备利用率。

## 开发交付记录

### 1. 修改摘要

| 原表行号 | 调整 | 使用条件 |
|---|---|---|
| 8、136、183、188 | [MoE 路由统计](../../nanochat/training_routes/experts.py)合并同设备各层的计数归约和报告回读 | 已开启偏置更新或路由报告时自动使用 |
| 33、34、192 | [FIM](../../nanochat/training_routes/fim.py)缓存词元首字节分类，减少列表与序列复制，补齐[数据恢复](../../nanochat/dataloader.py)的种子记录 | 已启用代码补全的 BASE、CPT 和 MID |
| 38、81、94 | [CPT 重叠筛查](../../nanochat/training_routes/overlap.py)用相邻窗口的公共片段先排除无关区域 | 既有 `--reject-overlap-tokens N`，窗口宽度至少 8 且达到建表条件 |
| 5、22、25、50、51、78、89、118 | [RLVR](../../nanochat/training_routes/policy.py)对动作计分分块，覆盖简单更新和带旧策略的更新 | `scripts.rlvr_train --loss-chunk-size N` |
| 20、22、25、51、141 | [SFT](../../scripts/chat_sft.py)的稀疏输出头支持选行后分块，支持分区权重 | `--sparse-lm-head-capacity K --loss-chunk-size N` |
| 20、25、50、51、141 | [纯文本蒸馏](../../nanochat/training_routes/stage_options.py)支持只投影回复位置并分块计算硬标签 CE | `scripts.distill_train --response-active-only --cuda-graph off --loss-chunk-size N` |

后面三项共用输出层分块机制，按训练入口分别记录。N 在重叠检查中表示匹配宽度，在输出投影中表示每块最多处理的位置数。K 是稀疏容量。以上为增量参数，均未运行。分块值 0 表示关闭。

### 2. 影响范围与依据

**专家路由。** 第 8 行补读 Megatron-LM 的[收集各层专家计数](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/distributed/finalize_model_grads.py#L432-L470)和[统一归约](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/moe/moe_utils.py#L1535-L1545)，文件短码分别为 `b480baa50d` 和 `fb26b8196e`。[DBRX](https://github.com/huggingface/transformers/blob/main/src/transformers/models/dbrx/modeling_dbrx.py#L339)与 [Mixtral](https://github.com/mistralai/mistral-finetune/blob/main/model/moe.py#L19)用于区分路由规则与负载统计。本地仅调整 finish_routing。若参与的 L 层计数都在同一设备，分布式调用从每层一次改为同批一次，按原宽度拆分 int64 计数。缺失层补零，偏置仍逐层去均值和裁剪，报告分别回读整数计数及 FP32 峰均比。跨设备保留原归约顺序，放弃的更新只清理待处理计数。未更改路由选择、专家参数和检查点布局。

**代码补全。** [BigCode permute](https://github.com/bigcode-project/Megatron-LM/blob/multi-query-attention/megatron/data/gpt_dataset.py#L726)区分前缀在前与后缀在前的采样顺序，[StarCoder](https://github.com/bigcode-project/starcoder/blob/main/finetune/finetune.py#L130)提供定长数据处理对照。本地缓存限于单个 FillMiddle 实例，每个遇到的词元 ID 只记首字节是否为边界。末尾仍单独解码，排除截断字符。BASE 抽样落空时直接返回原文档，CPT 和 MID 仍屏蔽提示区域。选切点改为抽取有序下标再映射，保留原抽样次数。有限顺序纯 PSM 也会使用切分种子，旧记录中种子为空或与当前设置不符时不允许精确续训。没有改写历史检查点。

**CPT。** 第 38、81 行 [RedPajama](https://github.com/togethercomputer/RedPajama-Data/blob/main/app/src/dedupe/minhash.py#L8)和 [Marin](https://github.com/marin-community/marin/blob/main/lib/marin/src/marin/processing/classification/deduplication/fuzzy_minhash.py#L39-L57)提供候选筛查思路，第 94 行 [Open-Instruct](https://github.com/allenai/open-instruct/blob/main/decontamination/search.py#L68-L110)提供连续片段匹配对照。具体分组方法由本地窗口约束推导。令宽度为 N，半窗长为 H = ⌊N/2⌋。从起点 i 开始的最多 N−H+1 个相邻窗口都包含区间 [i+N−H, i+N)。验证文档按单篇登记所有此类半窗，若该片段对应的位未设置，可跳过整组。命中时逐窗查原有的 128 位指纹集合。位表冲突只增加候选量。检查发生在文档分窗前，文档之间不拼接。

累计符合条件的验证词元或能分组的训练起点达到 16,384 时启用位表。每个 rank 增加 16 KiB 或 2 MiB，另有建表前的短期缓冲。验证侧需额外扫描。重复语料、短文档或位表接近饱和时，收益可能很低。

**分块计分。** [MiniMind](https://github.com/jingyaogong/minimind/blob/master/model/model_minimind.py#L239)、[BERT](https://github.com/google-research/bert/blob/master/run_pretraining.py#L240)和 [ms-swift](https://github.com/modelscope/ms-swift/blob/main/swift/trainers/seq2seq_trainer.py#L104)提供按行投影参考。[RWKV-LM](https://github.com/BlinkDL/RWKV-LM/blob/main/RWKV-v7/train_temp/src/model.py#L863)和 [LitGPT](https://github.com/Lightning-AI/litgpt/blob/main/litgpt/pretrain.py#L426)提供分块计算对照。未引入额外正则项、采样词表、权重或外部依赖。

- [RLVR 简单路径](../../scripts/rlvr_train.py)与[阶段入口](../../scripts/stage_train.py)共用[动作分块](../../nanochat/training_routes/chunked_loss.py)。正数自动选择动作行，可与 `--rlvr-active-only` 一起使用。保留整条因果输入，按现有预取协议传入动作下标。旧策略、参考模型、当前策略使用一致的温度与行序。[PPO 价值头](../../nanochat/training_routes/actor_critic.py)仍在同一批动作隐藏行上预测。参照 [OpenRLHF 的聚合口径](https://github.com/OpenRLHF/OpenRLHF/blob/main/openrlhf/models/loss.py#L11-L39)和 [trlX 的 PPO 输入](https://github.com/CarperAI/trlx/blob/main/trlx/trainer/accelerate_ppo_trainer.py#L127)，只拼接逐动作对数概率，随后按原逻辑计算 KL、裁剪、序列平均或全局动作分母。EP 填充仍单独走单词元路径。
- [稀疏输出头](../../nanochat/gpt.py)先按容量选行，未用的行按原忽略值处理，超容量继续走稠密分块。逐词元损失还原原位置后再应用分区权重。参考 [LLaMA-Factory 多轮掩码](https://github.com/hiyouga/LlamaFactory/blob/main/src/llamafactory/data/processor/supervised.py#L48)及 [Mistral 有效分母](https://github.com/mistralai/mistral-finetune/blob/main/finetune/loss.py#L7)，避免短尾块与完整块等权。文本回复的 `--response-active-only` 仍排除 `--teacher-dir` 和 CUDA Graph，带教师模型的软目标保持 `--kd-chunk-size`。
- [恢复配置](../../nanochat/training_routes/recompute.py)补记实际生效的 `sparse_loss_chunk_size` 和 `rlvr_loss_chunk_size`。旧版两条路径接受过分块参数，但稀疏或动作投影未实际分块。旧断点缺少生效记录时按原路径续训并提示，原始参数仍受恢复约束。新记录与请求不符时拒绝恢复。纯文本蒸馏此前禁止这个组合，直接复用已有选项约束。

### 3. 历史 Bug 防复发检查

| 历史风险 | 本轮关联与后续检查 | 结果 |
|---|---|---|
| CUDA 生命周期 | 预取动作下标、选行、反向重算、图捕获、累积多微批和报告回读 | 未验证 |
| 数值 | FP32、BF16、空标签、末块权重、低温度和大于 2²⁴ 的专家计数 | 未验证 |
| 训练正确性 | 各阶段损失、全局目标分母、无信号跳步、策略复用和价值头更新 | 未验证 |
| 采样和上下文 | PSM/SPM 抽样顺序、UTF-8 末端、工具观察、终止动作和 GSPO 边界 | 未验证 |
| KV 与注意力 | 主干和缓存接口无改动，需用相同策略生成及动作重算对照 | 未验证 |
| 检查点 | 有限 FIM 种子、历史稀疏配置、新旧路径、断点与连续多步比较 | 未验证 |
| 数据和分词器 | 词元分类缓存隔离、半窗筛查与原完整扫描、追加验证文档和跨窗命中 | 未验证 |
| 分布式与优化器 | 各 rank 层顺序、空反向、归约、专家偏置、梯度及优化器状态 | 未验证 |
| 性能和质量 | 比较不同序列长度、路由层数、重复比例、分块数及位表饱和程度 | 未验证 |

### 4. 新发现问题

- P0 潜在影响为分布式通信不一致或数据泄漏漏检。需要真实多卡及完整重叠扫描对照，无运行结论。
- P1 包括有限 PSM 种子缺失可能导致切分漂移、稀疏路径恢复行为漂移、动作与价值错位。已加入配置约束与相应对照用例。
- P2 包括索引额外内存、回放重复计算和归约舍入。P3 为参数说明与实际适用范围不符，已更新[参数说明](../训练方法/training_routes.md)和命令帮助。

### 5. 测试结果

新增或扩展的测试源码包括 [MoE](../../tests/test_moe_routing_reduction.py)、[FIM](../../tests/test_fim_spm.py)、[CPT 重叠](../../tests/test_cpt_overlap.py)、[动作分块](../../tests/test_post_training_optimizations.py)、[PPO、GSPO 与 DAPO 恢复](../../tests/test_policy_algorithms.py)、[稀疏输出](../../tests/test_sparse_lm_head.py)、[分区权重](../../tests/test_regional_sft.py)、[SFT 续训](../../tests/test_sft_trajectory.py)、[文本教师](../../tests/test_ampere_quality.py)和[阶段训练入口](../../tests/test_completion_training.py)。

按用户要求只开发。验证命令无，执行 0，通过 0，失败 0，未统计跳过数量。仅做开发所需的源码、审计、上游资料与基线读取。未运行编译、静态检查工具、测试、训练或基准。开头列出的 WSL 环境用于后续验收。

### 6. 数值正确性

损失、梯度、梯度范数、参数更新、优化器状态、随机数状态、数据游标和断点恢复轨迹均未验证。

### 7. 性能对照

原版与新版的吞吐、显存、运行时间、CPU 占用、GPU 利用率和变化百分比均未测量。归约次数及每次投影行数描述的是代码路径，实际训练收益待测。

### 8. 最终结论

**BLOCKED**。六处开发及配套用例已写入工作区，按要求暂缓验收。
