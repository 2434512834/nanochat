# 公开资料对照

以论文公开目标和官方实现定位差距。部分链接核至摘要或仓库说明，不能作为逐行复现证明。未使用闭源模型的假设参数、数据或能力百分比。算法公式与差异另见 [偏好和策略](14_REINFORCEMENT_LEARNING.md)。

|公开资料|核心机制与当前路径|取舍、成本和验证|
|---|---|---|
|[Attention Is All You Need](https://arxiv.org/abs/1706.03762)、[LLaMA](https://arxiv.org/abs/2302.13971)|softmax(QKᵀ/√d+mask)V，gpt 和 plain 提供稠密参照，DSA 限制可见集合|保留参照，成本低，同权重查前向、梯度与缓存|
|[Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)|固定近似 C≈6ND 下拟合验证损失的规模与数据项，training_plan 和 scaling_law 提供试验入口|优先做，成本中高，预留深度作外推检验，不能套固定比例到 SFT 和 RL|
|[InstructGPT](https://arxiv.org/abs/2203.02155)、[Constitutional AI](https://arxiv.org/abs/2212.08073)|示范、偏好和反馈迭代，常用二元偏好概率 σ(r胜−r负)。本项目能做回复和偏好监督|高优先级，标注和审计成本高，盲审误拒、事实和指令回归|
|[DeepSeek-V3](https://arxiv.org/abs/2412.19437)、[Qwen2.5](https://arxiv.org/abs/2412.15115)|分阶段训练、数据组织与多域后训练。项目有可选 MoE、MTP 和七段 CPT，不能推定实现等价|先验证有效数据分配与能力保持，成本中高，等算力多种子|
|[DeepSeek-R1](https://arxiv.org/abs/2501.12948)、[Kimi k1.5](https://arxiv.org/abs/2501.12599)|推理反馈、候选与预算。项目有冷启动、策略更新、修订蒸馏|优先测首答和预算曲线，长采样成本高，分离验证器增益|
|[Let's Verify Step by Step](https://arxiv.org/abs/2305.20050)|过程标签与终答分开，项目为累计行前缀二分类|优先独立标步，成本高，按首错位置、长短与域外比较|
|[FlashAttention](https://arxiv.org/abs/2205.14135)、[YaRN](https://arxiv.org/abs/2309.00071)|分块精确注意力和位置扩展分属两个维度。本仓有 SDPA 与 rotary，外部内核依赖未齐|暂缓默认切换，成本中，真长文前反向、解码和短题保持|
|[Megatron-LM](https://github.com/NVIDIA/Megatron-LM)、[DeepSpeed](https://github.com/deepspeedai/DeepSpeed)、[PyTorch FSDP](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html)|分片与多维并行。已有手工梯度归约和部分状态分片|复用优先，成本高，先双进程权重与故障恢复对照|
|[verl](https://github.com/verl-project/verl)、[OpenRLHF](https://github.com/OpenRLHF/OpenRLHF)|采样、训练、奖励等工作负载的分布式协作。本仓有本地组采样和队列|等本地奖励校准后再评估，成本高，核验版本滞后与吞吐|

即使资源充分，错误隔离、漂移的目标、未校准奖励、训练状态一致性和缺少独立验收也无法靠放大规模自动消失。针对 GPT-6、Claude、GLM 等未核实细节不作对标断言。
