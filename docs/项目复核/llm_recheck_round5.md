# 文字模型清单第五轮开发

## 修改前记录

已读[防复发规范](../regression-audit-policy.md)、相关历史审计及[前四轮记录](llm_recheck_development.md)。基线为 main@969605f505095606950f5ed4fa35be52d92606be，与本地 github/main 差异 0/0。按 Git 默认折叠目录计，152 个已修改文件、199 个未跟踪条目，无暂存改动。保留已有开发，尤其是优化器、训练入口和评估代码。环境沿用前轮的只读记录，WSL2 Linux 6.18.58.1、Ubuntu 24.04.1、Python 3.12、Torch 2.9.1+cu128、CUDA 12.8.90、Triton 3.5.1、pytest 8.4.2、RTX 4060 Ti、驱动 621.47。按用户要求仅开发，不执行验证。

### 目标、现状、影响路径与验收计划

1. 第 22、25、110、141 行。偏好训练的完整词表投影和反向中间量随回复长度增长，成对合批后仍会一次投影所有有效行。拟在 scripts/chat_dpo → scripts/stage_train → training_routes/stage_options、objectives、preference → stage_objectives 接入可选分块，保留整段上下文，按既有监督区间取行。KTO 的 KL 必须在完整回复求和后处理。风险为标签错位、跨对边界、重算、缓存和评估分歧。计划对照五种目标的损失、分数、梯度和恢复。
2. 第 111、141、149 行。跨分词器的训练入口 scripts/distill_train → stage_train → stage_options、objectives → byte_distillation.ByteTeacher 仍对所有公共字节锚点一次展开词表。拟让师生按相同锚点分块，保留小桶分布并重算学生投影。风险为稀疏锚点、不同分词边界、特殊符号、方向和尾块权重。待测正反 KL、冻结教师和错配拒绝。
3. 第 4、22、80 行。BASE 训练评估已分块，独立 eval/base_eval → eval/loss_eval → GPT.forward → projected_loss 默认全量。拟在独立 BPB 评估复用分块，限定作用域。风险为掩码、分桶合并、状态泄漏。待测两类评估、空 rank、异常恢复、与 CORE 和采样组合。
4. 第 25、78、89 行。scripts/chat_rl 的 get_batch → tensorize_rollouts → 微批 GPT.forward 在长提示和工具回复上投影大量无监督行。拟按主机侧已有掩码选用原生稀疏输出头。风险为补位、终止、全局分母、回放与断点配置不一致。待测稀疏与密集更新、混合奖励、空微批、分布式一致性及重启。
5. 第 17、157 行提供显存拆分视角。GPT.setup_optimizer → nanochat/optim.MuonAdamW.step → _reduce_muon、_compute_muon 存在多个同尺寸的临时缓冲。拟减少分布式堆叠和收集阶段的重复分配，保留参数回写、分片、尾部清零及集合通信顺序。风险为异步引用失效、非连续梯度、空所有权、别名及恢复。待测整除与带尾部的模拟和真实 Gloo/NCCL 多步更新。

九类风险均沿用全仓清单。以后在 WSL 固定输入、种子、权重、精度和设备，进行定向、回归与真实入口对照，记录损失、梯度范数、参数、优化器状态、RNG、恢复轨迹、数值异常和故障传播。同步预热后采集旧版与新版的耗时、吞吐、主机及设备峰值和变化百分比。

开发中补充数值风险。已有 DPO 对非有限间隔显式报出非有限损失。KTO、SimPO 和 ORPO 的 sigmoid 或 logsigmoid 在极端输入时可能返回有限值，绕过训练入口的损失检查。拟在这些目标共用的聚合处保留异常信号，让各 rank 继续走现有失败处理。验收应同时覆盖密集与分块的非有限输入和正常有限值的梯度。

## 开发交付记录

### 1. 修改摘要

| 原表行号 | 开发内容 | 启用方式 |
|---|---|---|
| 22、25、110、141 | DPO、IPO、SimPO、ORPO、KTO 仅为有效回复位置分块打分 | `scripts.chat_dpo --loss-chunk-size N` |
| 111、141、149 | 跨分词器蒸馏按师生共有的回复字节边界分块计算下一字节及控制符分布 | `scripts.distill_train --cross-tokenizer --kd-chunk-size N` |
| 4、22、80 | 独立普通 BPB 和分桶 BPB 共用原生模型的分块输出头 | `eval.base_eval --eval bpb --bpb-loss-chunk-size N` |
| 25、78、89 | 原生在线 RL 只为采样动作投影完整词表 | `scripts.chat_rl --rl-active-only` |
| 17、157 | 多卡 Muon 减少梯度堆叠和参数收集的临时缓冲 | 原生 MuonAdamW 的多 rank Muon 分支自动使用 |

表中 N 是正整数，0 关闭分块。参数为现有命令的增量，仍需按各入口提供模型和数据等必填项。例示参数没有执行，未设定推荐块大小。五项开发有多行来源重叠，不能把行数当成功能数。

### 2. 影响范围、上游依据和适用条件

#### 偏好评分

[LitGPT 分块交叉熵](https://github.com/Lightning-AI/litgpt/blob/main/litgpt/pretrain.py#L426)、[BERT 选取隐藏行](https://github.com/google-research/bert/blob/master/run_pretraining.py#L240)与 [DPO 成对前向](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/trainers.py#L210-L217)提供对照。[偏好入口](../../nanochat/training_routes/objectives.py)先走完整因果主干，按主机上的已移位标签提取一段或多段监督位置。工具观察保留在上下文中，结束标记按原掩码处理。单条和合批共用[分块计分](../../nanochat/stage_objectives.py)，沿用模型词表裁剪及 softcap。反向重算输出头与 CE。每块可跨两条回答的边界，按各自长度求和后才计算目标。训练、难例排序和留出评估共用同一套计分规则。

离线 DPO 和 IPO 允许与冻结参考分数缓存配合。成对合批继续排除缓存、在线、专家与 KTO。KTO 训练用单条反馈，成对评测分别取两个效用。[KTO 实现](../../nanochat/training_routes/preference.py)按块累加可导的对数概率比和分离梯度的条件 KL，在整条回复级别把 KL 下限设为零，再计算效用。有限值下的既有数学目标保持不变，投影的矩阵形状和求和顺序仍可能影响近似平局。

#### 跨分词器蒸馏

[MiniLLM 回复区间](https://github.com/microsoft/LMOps/blob/main/minillm/minillm/losses.py#L126)、[Mistral 掩码分母](https://github.com/mistralai/mistral-finetune/blob/main/finetune/loss.py#L7)和 [Qwen2 位置选择](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen2/modeling_qwen2.py#L458)提供参考。本地的[公共字节边界算法](../../nanochat/training_routes/byte_distillation.py)沿用现有规则。两侧分别编码原始回复，按累计字节偏移的交集有序配对，保留首字节和结束标记的预测位置。各自的 token ID 和位置可以不同。

教师与学生各运行一次主干。教师逐块生成 256 个首字节桶和控制符桶的分布。学生反向只需重算分块投影、桶聚合和 KL。正向、反向两种 KL 均按公共边界总数归一化。只允许单个离线教师、纯软目标、不同分词器快照、相同控制符集合。该入口会自动启用有效位置选择。与第四轮同词表方案共用分块参数，跨词表仍排除 Top-K、路由混合和在线采样。

#### 独立评估与普通 RL

- [独立 BPB](../../eval/base_eval.py)复用 GPT 现有按位置分块的 NLL。第 4 行 [llm.c](https://github.com/karpathy/llm.c/blob/master/train_gpt2.c#L486)提示注意填充词表。第 80 行[教程](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch05/01_main-chapter-code/gpt_train.py#L35-L49)的按批平均不适合这里，仍按有效字节跨 rank 汇总。退出 BPB 或出现异常时恢复原配置，设置不带到 CORE 与采样。BASE 训练内已有分块能力，训练入口未重复增加参数。
- [OpenRLHF 分母](https://github.com/OpenRLHF/OpenRLHF/blob/main/openrlhf/models/loss.py#L11-L39)和 [prime-rl 动作检查](https://github.com/PrimeIntellect-ai/prime-rl/blob/main/src/prime_rl/trainer/rl/train.py#L117-L139)提示区分动作位置和词表维度。[普通 RL](../../scripts/chat_rl.py)沿用 tensorize_rollouts 校验过的同一组采样掩码，按微批统计动作数。原生稀疏头依旧对选中位置计算完整词表，并散回原矩阵。保留采样结束动作，忽略提示、强制插入和补位。全有效或无有效动作的微批沿用原计算。优势、全局分母、零信号跳步规则不变。[诊断回放](../../scripts/chat_rl_diagnostics.py)使用相同投影容量，训练开关写入续训配置与各 rank 一致性检查，旧断点缺项视为关闭。稀疏头使用普通 CE，可能失去密集 CUDA 融合 CE 的速度优势。

#### 多卡 Muon

第 17 行 [DeepSpeed 连续梯度桶](https://github.com/deepspeedai/DeepSpeed/blob/master/deepspeed/runtime/zero/stage_1_and_2.py#L1420-L1424)提供直接写入通信缓冲的思路，第 157 行[显存峰值拆分](https://github.com/FareedKhan-dev/train-llm-from-scratch/blob/main/scripts/train_transformer.py#L89)只作为测量口径。[本地实现](../../nanochat/optim.py)在可整除时直接归约堆叠结果，带尾部时写入预分配的有效前缀并清零剩余位置。完整分片直接发送更新后的参数栈，部分或空所有权的 rank 在归约、范数、裁剪及计算用完后复用私有梯度分片。收发存储分离，发送缓冲保留到 gather 等待完成。未重绑参数梯度，未改状态格式、单卡和专家本地分支。提前释放或覆盖会影响其他 rank 的结果，需真实异步通信验收。

### 3. 历史 Bug 防复发检查

| 类别 | 设计约束和仍待执行的检查 |
|---|---|
| CUDA 与生命周期 | 教师无梯度，重算显式传入块，gather 输入延长存活。需多流、延迟通信与内存压力场景 |
| 数值 | 分块后按整条回复或边界总数计算目标，非有限间隔传播到损失。需 BF16、极端 logits、短尾与平局 |
| 训练阶段 | 训练、评估、难例采样共用目标，普通 RL 的分母沿用原值。需固定数据对照和真实阶段切换 |
| 生成和上下文 | 只选择投影行，保留整段主干输入及采样终止动作。需工具、截断、强制动作及无信号窗口 |
| KV 与注意力 | 未改缓存接口和位置编码，BPB 后恢复模型设置。需 CORE、BPB、生成组合回归 |
| 检查点 | 分块数写入现有阶段设置，普通 RL 开关冻结。需旧断点和中断重启对照 |
| 数据与分词器 | 保留已移位标签和字节交集，拒绝边界计数错配。需跨 BPE、磁盘样本和分桶字节归属 |
| 分布式与优化器 | 保留集合通信顺序和填充规则。需 Gloo、NCCL、空所有权、多步参数与状态一致性 |
| 性能与代码质量 | 复用既有投影、重算和稀疏输出头。需同步计时、峰值显存、短回复与长回复的实际收益比较 |

### 4. 新发现问题

- P0 级潜在后果为训练更新或标签对齐错误。本轮没有运行证据可确认或排除此类回归。
- P1 风险包括多卡异步缓冲复用、跨回复分块计分及公共字节边界错位。另已让 KTO、SimPO、ORPO 的非有限效用或间隔显式传递到损失检查，这项保护也适用于关闭分块的路径。
- P2 风险为 BF16、聚合顺序、过小块的重算开销和 RL 的稀疏索引成本。P3 为旧说明与新增参数不一致，已更新[参数表](../训练方法/training_routes.md)。

### 5. 测试结果

已写入但未执行的用例包括[偏好目标](../../tests/test_preference_chunking.py)、[偏好入口和恢复](../../tests/test_completion_training.py)、[跨分词器和恢复](../../tests/test_kd_chunking.py)、[独立 BPB](../../tests/test_bpb_projection.py)、[动作投影](../../tests/test_chat_rl_rollout.py)、[RL 入口](../../tests/test_chat_rl_entry_smoke.py)及 [Muon 延迟通信模拟](../../tests/test_muon_distributed_buffers.py)。

按用户要求，验证命令无，执行 0，通过 0，失败 0，跳过数未统计。仅做开发所需的资料、源码和调用链阅读。未做编译、静态检查工具、单测、训练、端到端、分布式或 GPU 验收。开头环境为后续计划使用的环境。

### 6. 数值正确性

Loss、梯度、梯度范数、参数更新、优化器状态、RNG、断点恢复轨迹均未验证。没有模型质量或胜率结论。

### 7. 性能对照

旧版和新版的吞吐、显存分配和保留峰值、主机内存、运行时间及变化百分比全部未测。分块仅限制一次输出投影的行数，不能据此推算整次训练的显存或提速比例。

### 8. 最终结论

**BLOCKED**。五项开发和配套用例已写入工作区，按用户要求暂缓全部验收。
