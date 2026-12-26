# 纯文字 LLM 技术差距与成熟度

**可以从零训练，不能签发全生命周期验收。** 关键差距集中在更新正确性、跨阶段状态、评测隔离和可复现实证。完整证据及复现编号见[总报告](../审计/LLM_FULL_AUDIT.md)、[优化审计](../审计/LLM_OPTIMIZATION_AUDIT.md)和[生命周期](../审计/LLM_TRAINING_LIFECYCLE.md)。本地文件是判定唯一依据。外部链接只说明可对照的技术，不据此推断本地接入、相同实现或同等质量。按要求没有审计 Git、远端 nanochat 或其他项目的提交。本节使用官方文档、技术报告与作者论文。

本表冻结在修复前的本地基线上，定位工程缺口。随后按要求修复的项目和实测结果见[总报告](../审计/LLM_FULL_AUDIT.md)。单项回归修复不自动提高整阶段评分。

## 1. 评分方法

评分单位是表中标明的可交付能力。0 缺失，1 仅接口，2 部分可用或重要配置失败，3 主要实现齐备但整体验证不足，4 界定的主要路径完整且测试通过，5 有持续高强度、跨环境、故障和质量验证。完成度为得分除以 5。离散分值用于排序，不能解释成训练成功概率、实现比例、对标模型能力百分比或项目验收结果。P0 优先于总分，选配路线的 P0 只拦对应配置。每行证据均有范围限制，不将硬件数量、模型水平、语料规模计分。

|技术领域|当前实现|实际验证|开源社区成熟方案|当前差距|优先级|分/5|完成度|
|---|---|---|---|---|---|---:|---:|
|模型架构|原生稠密 Decoder、SwiGLU/ReLU²、残差和 RoPE|原生随机初始化、前反向、重载与生成|Transformer、Llama、Mistral|额外 MTP 头和 GDN 变体有阻断，评分只计原生稠密主干|P0 变体|4|80%|
|Attention|GQA/MHA、MLA、DSA、混合递推|SDPA 与多种定向测试，参考门控形状报错|SDPA、FA、GQA|参考 GDN、组合准入与跨后端证据|P0|2|40%|
|RoPE|原生、部分旋转、线性、NTK|短序列、缓存、扩窗相关测试|原生训练，必要时 YaRN|扩窗质量、原窗口回归未实证|P1|3|60%|
|Tokenizer|Rust BPE、字节词表、快照和哈希|真实训练、回环、BASE 和 SFT 重载|HF Tokenizers、字节级 BPE|需更多混语言与坏编码属性测试|P2|4|80%|
|数据处理代码|转换、画像、清洗、去重、来源审计|原始 JSONL 到权重测试，L5 失败|Datasets 分片、明确的数据版本|阶段 JSON 解码不一致，非强制全域隔离|P1|2|40%|
|Base Pretraining|移位 CE、混合优化器、验证和续训|20 步 CPU 对照和 20 步 CUDA 实跑，OPT-01/03|按 token 计量、更新边界提交|短计划衰减不安全，MTP 组合断链|P0|2|40%|
|MID/CPT|七阶段、回放、FIM、上下文扩展|小型 CPT 更新、恢复和 L2 反例|分域续训、保留集回归|周期验证改变模式，七段串行未全跑|P0|2|40%|
|SFT|角色掩码、会话隔离、加权、早停|CPU 真实入口 3 步及两次续训，V2 反例 L1/L3|模板绑定、按监督 token 归一化|直接入口成功，编排恢复未闭环|P0|2|40%|
|Preference|候选对、排序、奖励头|偏好、奖励单测和真实微型 DPO|InstructGPT、TRL Reward|人评一致性、标注偏好和奖励漂移校准|P1|3|60%|
|DPO|冻结参照、DPO/IPO/SimPO 分支|一步权重变化、重载和 L5 负例|TRL DPO|数据契约、跨阶段多次恢复与泛化|P1|3|60%|
|RL|chat_rl、RLVR、联合任务、轨迹审计|跳步恢复、分布式小样本，部分 rollout 受控|GRPO、RLVR、独立奖励验证|真实长跑、异步策略偏差、奖励投机与 L6|P1|3|60%|
|Alignment & Safety|拒答/行为标签、验证器与探针|局部评测，未做独立对抗评测|公开安全卡、红队和回归集|政策版本、误拒率、越狱与幻觉门槛|P1|2|40%|
|Optimizer|Muon+AdamW、分片、范数检查|衰减反转、损坏状态探针与 Gloo|PyTorch、Megatron 分布式优化器|更新及恢复契约，跨卡验收|P0|2|40%|
|Learning Rate|分组、批量缩放、阶段曲线|计划函数、端点用例、恢复对照|WSD/余弦、显式进度单位|与 WD 联动超界，辅助阶段端点定义不同|P0|2|40%|
|Precision|显式混合精度、FP16 scaler、FP8 选配|原生 BF16 CUDA，Qwen4 融合 CE 梯度反向|AMP、FP32 主权重、TE|融合目标偏差、低精度嵌入更新|P0|2|40%|
|Gradient|全局有效量、裁剪、非有限拒绝|异权累积、空 rank、缺梯度和 Gloo|按全局有效量同步|Stage 单 rank 失败与 NCCL 不确定|P1|3|60%|
|Memory Optimization|分块损失、重算、按需投影、分片|单卡若干算子，未做固定条件全模型 A/B|Checkpoint、ZeRO、分块 CE|组合内存与吞吐验证|P2|3|60%|
|Checkpoint|带摘要的清单、原子提交、rank 分片|磁盘不足、并发发布、坏片回退、真实重载|DCP、带 manifest 的提交|磁盘完整性较好，语义状态与跨拓扑另计|P1|4|80%|
|Resume|状态、游标、RNG、调度及预算|直接 BASE/SFT 通过，V2、周期验证反例|状态快照与确定性重放|L1、L2、分布式容错|P0|2|40%|
|Evaluation|BPB、中文/多轮、推理、严格选模|两套题真实计分，L4 泄漏负例|固定协议、盲测、配对比较|缺强制交集，开发与最终集可重复|P0|2|40%|
|Inference|KV、分块、前缀、流式与连续调度|贪心一致，HTTP 本地测试，L6 失败|Transformers、PagedAttention|RLVR 路由、边界契约、服务调度功能较窄|P1|2|40%|
|Quantization|原生 MX-QAT/打包 FFN，独立 Qwen 转换|打包单测，正式质量未验|分组量化、校准和实测 kernel|缺原生通用 INT4/8 交付与质量门槛|P2|2|40%|
|Distillation|硬标签、教师 logits、多教师与学生采样|硬/软 KD 真实一步和重载|温度 KL、序列蒸馏|跨词表、长程教师对照和收益未验|P2|3|60%|
|Long Context|原生长度、MID 延长、验证报告绑定|位置和边界测试，超长示例 L3 失败|原生训练、扩窗后分长度验证|缺长短任务联合证据，裸 forward 策略不同|P1|2|40%|
|Reproducibility|源码及依赖指纹、配置、训练记录|本地 SHA 和直接续训一致，L2 反例|环境锁定、重放、候选谱系|跨模式、硬件和故障矩阵|P1|2|40%|

评分保守之处在于同一模块存在一条成功路径和一条静默错误路径时，以受影响的承诺范围计分。无额外奖励给实现了许多互斥实验的目录。缺少安全评测闭环的项目也能训练出一个 Base。

## 2. GPT 与 Claude 的公开证据边界

|类别|能观察到的公开证据|本地判定及下一道验收|
|---|---|---|
|已具备|[GPT-4 技术报告](https://arxiv.org/abs/2303.08774)描述下一 token 预训练及后训练。[InstructGPT](https://arxiv.org/abs/2203.02155)描述示范、偏好、奖励模型和强化学习。|BASE 和 SFT 是可执行的同类训练环节。原生偏好对、奖励头、可验证奖励也有独立实现。看 `scripts/base_train.py:1382–1915`、`scripts/reward_train.py` 和阶段入口。不能从相同环节推导训练配方等价。|
|部分具备|[OpenAI 推理训练研究](https://openai.com/index/learning-to-reason-with-llms/)公开 RL 与测试时计算的关系。[Claude 3.7](https://www.anthropic.com/news/claude-3-7-sonnet)公开直答和扩展思考以及预算控制。|有 `nanochat/reasoning/protocol.py`、`scripts/reasoning_search.py`、`scripts/rlvr_train.py`、冷启动和多候选验证。应在相同 token 预算下扫直答、单轨、多轨的正确率、截断率与成本，模型独答与工具增强分榜。|
|部分具备|[GPT-5 系统卡](https://openai.com/index/gpt-5-system-card/)公开路由和幻觉、指令遵循改进，[Claude 4 系统卡](https://www.anthropic.com/claude-4-system-card)公开错位行为、奖励投机等评估。|有角色和行为评分、能力矩阵、验证器以及 `eval/strict.py`。L4 表明最终评测的独立性不能仅靠冻结 ID 保证。必须另测拒答边界、证据引用、虚构、风格鲁棒性和多轮行为。|
|尚未具备|[Anthropic Constitutional AI](https://www.anthropic.com/research/constitutional-ai-harmlessness-from-ai-feedback)公开原则批评、修改、AI 偏好反馈研究。[Anthropic 系统卡目录](https://www.anthropic.com/system-cards)公开模型级能力、安全评估及发布判断。|未见一条内建且验收过的、绑定政策版本与人工复核的完整 AI 反馈流水线，未见按风险族自动拦截发布的完整制度。可先补高质量成对标注与盲测。CAI 只是可选方法。未找到对等的在线跨模型路由质量闭环，它属于产品能力。|
|公开资料不足|以上技术报告和系统卡能支持评估类别的比较。|两家各代模型具体层数、内部注意力、权重格式、优化器和分组、峰值 LR、清洗器、去重阈值、集群拓扑、RL 损失权重与当前产品路由细节均不能从这些资料确定。不按未知项扣分。|

## 3. 哪些公开技术值得移植

|参照|证据与本地取舍|
|---|---|
|Qwen|[Qwen3](https://arxiv.org/abs/2505.09388)公开混合思考与多语言后训练。可借鉴模式切换评测。本地 `text_profile=qwen4`、`--qwen` 外部运行时和官方权重对齐是三件事。Qwen3 报告无法证明本地另一版本公式正确。|
|DeepSeek|[V2](https://arxiv.org/abs/2405.04434)的 MLA、[V3](https://arxiv.org/abs/2412.19437)的负载平衡与 MTP、[V3.2](https://arxiv.org/abs/2512.02556)的 DSA 对应本地实验方向。先对照缓存、索引召回、退化和每个有效目标的代价。[R1](https://arxiv.org/abs/2501.12948)可参考冷启动、拒绝采样与 RL 的顺序，不要求照搬其阶段数。|
|Llama|[Llama 3](https://arxiv.org/abs/2407.21783)披露了长上下文训练和多轮后训练。优先补阶段谱系和跨长度回归。上下文上限取决于训练与验证记录。|
|Gemma、Mistral|[Gemma 3](https://arxiv.org/abs/2503.19786)讨论局部和全局层比例。[Mistral 7B](https://arxiv.org/abs/2310.06825)结合 GQA 和滑窗。适合对照 L 与 SSL 的质量、实际访存和缓存峰值。局部 mask 不会自动节省已分配的 KV。|
|Kimi|[Kimi K2](https://arxiv.org/abs/2507.20534)的 MuonClip 引入 QK 控制，[Kimi Linear](https://arxiv.org/abs/2510.26692)属于混合线性注意力研究。本地 `attention_common.py:109–112` 的 QK norm 和常数缩放不能证明实现了 MuonClip。先记录极值与更新比例。|
|GLM|[GLM-4.5](https://arxiv.org/abs/2508.06471)讨论直接回答与思考、专家迭代和 RL。[GLM-5](https://arxiv.org/abs/2602.15763)提供后续工程参照。应分别评价基础推理、工具轨迹和任务成功，避免混合口径。|

## 4. 算法证据与依赖取舍

- **规模与架构。** [Transformer](https://arxiv.org/abs/1706.03762)提供因果自注意力和前馈层基础。位置表示、稳定归一化、残差与正确监督是这里的关键。学习式位置、Post-Norm、GeLU 不是待补清单。[Scaling Laws](https://arxiv.org/abs/2001.08361)和[Chinchilla](https://arxiv.org/abs/2203.15556)讨论给定目标和成本时的数据与模型权衡。不能由此推出本地默认 token 比、每组 LR 或训练质量。保留 `scripts/scaling_law.py` 的独立预测与留出验证。
- **优化器与精度。** [AdamW](https://arxiv.org/abs/1711.05101)、[AdamW 缩放研究](https://arxiv.org/abs/2405.13698)支持把解耦衰减与预算一起分析。后者不能给 Muon 的符号掩码、宽高倍率和极短计划背书。对照 [Muon 作者说明](https://kellerjordan.github.io/posts/muon/)和 [PyTorch 2.9 Muon](https://docs.pytorch.org/docs/2.9/generated/torch.optim.Muon.html)时要校准动量与正交化系数。参考 [AMP](https://docs.pytorch.org/docs/2.9/amp.html)、[FP8 格式](https://arxiv.org/abs/2209.05433)与 [Transformer Engine](https://docs.nvidia.com/deeplearning/transformer-engine/examples/fp8_primer.html)按算子确定稳定精度。正式 A100/A800 采用 BF16 计算，不能靠改 dtype 让整条链满足精度要求。
- **注意力与服务。** [GQA](https://arxiv.org/abs/2305.13245)减少 KV 头，[FlashAttention](https://arxiv.org/abs/2205.14135)和 [FA3](https://arxiv.org/abs/2407.08608)优化计算与数据搬运。[SDPA 文档](https://docs.pytorch.org/docs/2.9/generated/torch.nn.functional.scaled_dot_product_attention.html)说明 dispatch、mask 和 dropout 契约，故必须记录预检及真实执行。[Gated DeltaNet](https://arxiv.org/abs/2412.06464)、[线性注意力并行内核](https://arxiv.org/abs/2312.06635)改变了状态处理和并行方式。采用前先过长序列参考及分块一致性。[YaRN](https://arxiv.org/abs/2309.00071)是候选扩窗实验。[PagedAttention](https://arxiv.org/abs/2309.06180)和 [FlashInfer](https://docs.flashinfer.ai/)只在压测确认碎片或解码调度瓶颈后引入。
- **后训练。** [DPO](https://arxiv.org/abs/2305.18290)与 [TRL DPO](https://huggingface.co/docs/trl/en/dpo_trainer)可核对参照对数概率和 prompt 掩码。[PPO](https://arxiv.org/abs/1707.06347)与 [DeepSeekMath 中的 GRPO](https://arxiv.org/abs/2402.03300)提供不同的策略更新和优势估计参考。[TRL GRPO](https://huggingface.co/docs/trl/en/grpo_trainer)可用于核对组、长度与归一化约定。RLVR 描述奖励来源，可以同多种策略更新搭配。偏好数据可靠时先 DPO，规则可验证时选 RLVR，两个阶段可在独立保留集上比较先后顺序。无需集齐所有算法。[蒸馏](https://arxiv.org/abs/1503.02531)关注教师软分布，只有答案的训练应另标序列蒸馏。
- **数据、权重与评测。** 用 [Datasets streaming](https://huggingface.co/docs/datasets/en/stream)、[Tokenizers](https://huggingface.co/docs/tokenizers/en/index)对照分片顺序及字节往返。用 [Transformers 生成参数](https://huggingface.co/docs/transformers/en/main_classes/text_generation)界定 Top-P、重复惩罚等可选参数。若需要对外交付，可增加 [Safetensors](https://huggingface.co/docs/safetensors/en/index) 导出、配置转换和重载数值对照，但它本身不保存完整训练恢复语义。[Evaluate](https://huggingface.co/docs/evaluate/en/index)和 [lm-evaluation-harness 作者的复现研究](https://arxiv.org/abs/2405.14782)可参照任务版本、提示、计分脚本与样本追踪。先堵住 L4，再谈扩榜。
- **训练基础设施。** [Accelerate](https://huggingface.co/docs/accelerate/en/usage_guides/checkpoint)、[Lightning](https://lightning.ai/docs/pytorch/stable/common/checkpointing_basic.html)的状态保存与恢复可以作为契约清单。[DeepSpeed ZeRO](https://deepspeed.readthedocs.io/en/latest/zero3.html)、[Megatron Core](https://docs.nvidia.com/megatron/dist-optimizer)、[PyTorch DCP](https://docs.pytorch.org/docs/2.9/distributed.checkpoint.html)可用来对照分片、通信和拓扑变化。当前先保留已有训练循环，避免同时引入第二套优化器所有权和第二个进度计数器。[PEFT](https://huggingface.co/docs/peft/en/index)与 Unsloth 类微调框架是下游选择，独立的适配器需求出现后再做收益实验。本次未核实 Unsloth 的特定版本行为。

## 5. 最终取舍

**必须补齐**的工作是更新和状态检查、跨阶段恢复、评测分区、受支持配置表与上线前最小安全评估。**建议补齐**的是统一模型加载、配置回放、强制输入摘要、跨语言和长短上下文回归、按需对外导出。**目前没有必要**同时加入所有位置编码、Norm、优化器、偏好目标、推理引擎、GPU kernel 或每个厂商命名的变体。发布目标只要原生稠密模型时，可先隔离未通过的实验分支，不必因此推迟无关的离线实验证明。详细顺序见[实施路线图](LLM_IMPLEMENTATION_ROADMAP.md)。

**修复后补充。** L1–L6、OPT-01–07 和 GDN 参考形状等已进行针对性修复。另已接入本机量化 Qwen4-35B-A3B 教师，保留 26 个经答案筛选的例子，实测独立学生训练和恢复。仍未取得大规模教师增益、官方同精度权重对齐或同场 GPT、Claude 盲测证据。以[总报告](../审计/LLM_FULL_AUDIT.md)的修复后结果为准。
