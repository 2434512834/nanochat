# 公开技术对照

本报告绑定 [总审计中的本地内容清单](../审计/FULL_REPOSITORY_AUDIT.md)。 公开论文和产品文档用于对照，未读取远程仓库或提交历史。在线文档的版本可能高于本机，实测适用范围以 WSL 原始数据为准。

|项目和公开证据|本地证据与工程取舍|
|---|---|
|[PyTorch SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) 与 [强制后端](https://docs.pytorch.org/docs/stable/generated/torch.nn.attention.sdpa_kernel.html)|nanochat/flash_attention.py 采用 SDPA，自动选择受形状、mask、dtype 影响。保留数学实现作验算。依据 profiler 报告实际算子，避免仅记开关。|
|[Transformers Trainer](https://huggingface.co/docs/transformers/en/main_classes/trainer)|标准训练有 checkpoint、评价、日志与恢复。自研保留打包游标、全局监督目标计数和分组 Muon 的必要性，减少多入口各自保存同一状态的风险。|
|[TRL DPO](https://huggingface.co/docs/trl/en/dpo_trainer)|本地 stage_train + encoding 使用同提示 chosen/rejected、冻结参考和回复掩码。诊断跑过一对偏好。仍需长度分层、参考概率缓存一致性、多种 β 下的独立更新对照。|
|[Megatron Core](https://docs.nvidia.com/megatron/dist-optimizer)、[DeepSpeed ZeRO](https://www.deepspeed.ai/tutorials/zero/)|两者提供训练状态分片方案。自研 optim.py / parallel.py 需匹配归约次序和恢复粒度。当前三入口单卡。扩到多卡以前，优先比较每 rank 状态与显存再决定是否迁移。|
|[FlashAttention-2](https://arxiv.org/abs/2307.08691)|精确注意力可改变并行与 IO，舍入仍有差异。本地通过强制内核及独立 FP64 对照检验，独立文档掩码单列，保留 SDPA 基线。|
|[FlashInfer](https://arxiv.org/abs/2501.01005)|面向推理服务，适合分页、批量解码。需要缓存页复用和前缀共享隔离测试，未装该库。禁止据此推断训练梯度。|
|[FLA 软件](https://pypi.org/project/flash-linear-attention/0.6.2/) 与 [GLA 论文](https://arxiv.org/abs/2312.06635)|线性递推具有不同状态契约。GDN、QSA 实验保留重算对照。本次未验证 FLA 外部内核，不能用普通 SDPA 等价结论覆盖。|
|[nanoGPT 教学路线](https://www.youtube.com/watch?v=kCc8FmEb1nY) 与 [nanochat 本地说明](../../README.md)|清晰的自回归语言模型是调试基准。当前项目增加多阶段晋级、独立文档、离线教师与严格发布。保留小模型数值基准，不将原说明里的成本或榜单当作本地结果。|
|[Unsloth 文档](https://unsloth.ai/docs)|量化与低显存微调适合已有权重的专项实验。引入优化前须先核实梯度、状态和峰值，当前单卡全参数训练不依赖它。|
|[Llama 3](https://arxiv.org/abs/2407.21783)|公开报告把数据治理、预训练、后训练、评测分开讨论。本地 GQA 和 SFT 有实测，数据授权、领域覆盖、长程退化曲线仍缺。|
|[Qwen3](https://arxiv.org/abs/2505.09388)|推理和非推理行为及后训练可分别评估。本地 Qwen4-35B-A3B 的依据是本机服务身份、提示及导出清单。Qwen3 报告不证明该服务架构或权重等价。|
|[DeepSeek-V3](https://arxiv.org/abs/2412.19437)|MoE、MLA、FP8 有特定基础设施假设。正式配置是 dense DSA。先证明索引器收益与模型更新，再考虑增加专家并行。|
|[Gemma 2](https://arxiv.org/abs/2408.00118)|软封顶和蒸馏有公开先例。需分清带 softcap 的训练头和原始 logits，已回归半精度交叉熵。教师文本监督与分布蒸馏分开报告。|
|[Mistral 7B](https://arxiv.org/abs/2310.06825)|GQA、滑动窗口可降低服务成本。缓存截断、RoPE 的绝对位置和全序列前向应共用对照样例。|

## GPT 和 Claude 的比较边界

[GPT-4 技术报告](https://arxiv.org/abs/2303.08774)公开了评测、可预测扩展和部分安全工作，未披露足够信息复原全部训练配方。[Anthropic 的 Constitutional AI 研究](https://www.anthropic.com/research/constitutional-ai-harmlessness-from-ai-feedback)介绍基于原则的修订和偏好反馈。该论文不代表每个 Claude 产品版本都采用相同细节。对标时应固定提示、上下文、可用工具、采样预算、评测日期和评分人，分别测推理、代码、事实性、多轮、拒答边界和流式延迟。当前没有对同一封存题集的 GPT / Claude 实测。详细领域拆分见 [前轮公开能力表](LLM_GAP_ANALYSIS.md)。

## 取舍优先级

短期采用现有 SDPA、FP32 归约与单卡工具，保留独立 CPU 数学基准。有必要自研的是可恢复的文档打包和监督契约。框架已有的通用调度、分布式优化、推理分页等实现，先以独立测试相互校验。增加后端的验收依据应为同一输入、同一权重下的误差、吞吐、显存和故障行为，具体数据见 [后端审计](../审计/ATTENTION_INFERENCE_AUDIT.md)。
