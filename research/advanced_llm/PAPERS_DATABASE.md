# 论文证据库

本轮以 arXiv 原文入口、首版日期和摘要核对题名、作者与技术方向，列首位作者或机构。原文没有给出本平台的实验结论。本地状态链接到 [实验记录](../../实验报告/前沿研究/BENCHMARK_RESULTS.md)、[训练策略](TRAINING_STRATEGIES.md) 与 [推理对照](REASONING_RESEARCH.md)。后续复现必须比对算法细节和实现。

|技术|原始论文|作者及首版|原理、优势与代价|本地差距、建议及验证状态|
|---|---|---|---|---|
|注意力 / MHA|[Attention Is All You Need](https://arxiv.org/abs/1706.03762)|Ashish Vaswani 等，12 Jun 2017|多头加权读出保留分组差异，长序列计算重|A0 训练基线，隔离头布局|
|注意力 / GQA|[GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245)|Joshua Ainslie 等，22 May 2023|多组查询共享 K/V，降低缓存，分组影响质量|A1，测缓存字节与生成|
|注意力 / MLA|[DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434)|DeepSeek-AI，7 May 2024|低秩压缩 K/V，需配套解压与位置处理|已有 mla.py，未进本轮矩阵|
|注意力 / GDN|[Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/abs/2412.06464)|Songlin Yang 等，9 Dec 2024|遗忘门与定向写入结合，固定状态有信息瓶颈|A3 和 A5，需检索证据|
|训练 / DeltaNet|[Parallelizing Linear Transformers with the Delta Rule over Sequence Length](https://arxiv.org/abs/2406.06484)|Songlin Yang 等，10 Jun 2024|块内并行与块间递推，状态边界需要检查|delta_chunk，保留逐步参考|
|位置 / YaRN|[YaRN: Efficient Context Window Extension of Large Language Models](https://arxiv.org/abs/2309.00071)|Bowen Peng 等，31 Aug 2023|按频段插值并调节温度，有外推前提|仅小规模位置实验，不作为原生证据|
|残差 / ReZero|[ReZero is All You Need: Fast Convergence at Large Depth](https://arxiv.org/abs/2003.04887)|Thomas Bachlechner 等，10 Mar 2020|零初始化门控有益深层优化，初期阻断支路梯度|待独立对照，现有零输出投影不等价|
|规模 / Chinchilla|[Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)|Jordan Hoffmann 等，29 Mar 2022|固定计算下同时分配数据与模型，依赖语料和尺度|不直接套用规模系数|
|偏好 / DPO|[Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290)|Rafael Rafailov 等，29 May 2023|用偏好对和参考策略优化对数比，依赖排序质量|已跑微型偏好实验，需盲测迁移|
|推理 / GRPO|[DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300)|Zhihong Shao 等，5 Feb 2024|用组相对奖励减少价值模型依赖，全同奖励会缺信息|已做短程探针，记录有效组|
|推理 / 过程监督|[Let's Verify Step by Step](https://arxiv.org/abs/2305.20050)|Hunter Lightman 等，31 May 2023|逐步监督能定位错误，需要可靠标签|算式与关系链可验，开放任务待扩|
|知识 / 蒸馏|[Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531)|Geoffrey Hinton 等，9 Mar 2015|软标签传递类别关系，需对齐输出空间|同词表 KD 探针，异词表只用文本|
|并行 / Ulysses|[DeepSpeed Ulysses: System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models](https://arxiv.org/abs/2309.14509)|Sam Ade Jacobs 等，25 Sep 2023|以头和序列之间的交换扩展长度，通信依赖拓扑|需多卡拆分训练实测|
|规模 / 经验律|[Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)|Jared Kaplan 等，23 Jan 2020|损失随计算量等变量变化，跨尺度外推有风险|需要多个预算点，8 步不拟合|
|MoE / 无辅助损失均衡|[Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts](https://arxiv.org/abs/2408.15664)|Lean Wang 等，28 Aug 2024|动态偏置调整选择，须管理跨步统计|原路由支持，尚未进入对照|
|注意力 / 滑窗|[Mistral 7B](https://arxiv.org/abs/2310.06825)|Albert Q. Jiang 等，10 Oct 2023|限制历史读取降低局部开销，直接远程证据可能不可见|已有窗口逻辑，需与检索指标同测|
|位置 / RoPE|[RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)|Jianlin Su 等，20 Apr 2021|相位差承载相对位置，频谱依赖旋转维度|全旋转与部分旋转对照|
|注意力 / DSA|[DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models](https://arxiv.org/abs/2512.02556)|DeepSeek-AI，2 Dec 2025|索引选候选后精算，打分成本仍在|A4 可训练代理，非原配方|
|评测 / RULER|[RULER: What's the Real Context Size of Your Long-Context Language Models?](https://arxiv.org/abs/2404.06654)|Cheng-Ping Hsieh 等，9 Apr 2024|改变任务数和干扰，单针成功不足以证明理解|仅自建多针和关联，未跑官方套件|
|位置 / ALiBi|[Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation](https://arxiv.org/abs/2108.12409)|Ofir Press 等，27 Aug 2021|按距离加线性偏置，会抑制远端|二次显存参考，限短序列|
|评测 / LongBench|[LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding](https://arxiv.org/abs/2308.14508)|Yushi Bai 等，28 Aug 2023|双语多任务长文本，题集许可与评分需逐项处理|拟离线固定数据和计分器|
|MoE / 细粒度|[DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models](https://arxiv.org/abs/2401.06066)|Damai Dai 等，11 Jan 2024|细粒度路由与共享专家，调度成本增加|A6 和 A7，本地共享宽度可设|
|残差 / DeepNorm|[DeepNet: Scaling Transformers to 1,000 Layers](https://arxiv.org/abs/2203.00555)|Hongyu Wang 等，1 Mar 2022|残差尺度配合特殊初始化，不能只换乘数|未实现，需深度扫描|
|MoE / Switch|[Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961)|William Fedus 等，11 Jan 2021|Top-1 降低路由计算，负载不均会溢出|可配 K=1，待公平吞吐对照|
|推理 / R1|[DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948)|DeepSeek-AI，22 Jan 2025|以反馈优化推理，奖励质量和泛化需审计|已有验证奖励探针，未复现训练|
|并行 / Ring|[Ring Attention with Blockwise Transformers for Near-Infinite Context](https://arxiv.org/abs/2310.01889)|Hao Liu 等，3 Oct 2023|分块轮转 K/V，掩码和通信重叠复杂|多卡未验|
|并行 / GShard|[GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding](https://arxiv.org/abs/2006.16668)|Dmitry Lepikhin 等，30 Jun 2020|用分片注解扩展条件计算，需设备布局|无自动分片验收|
|MoE / Expert Choice|[Mixture-of-Experts with Expert Choice Routing](https://arxiv.org/abs/2202.09368)|Yanqi Zhou 等，18 Feb 2022|专家选择 token，负载更均匀但每个 token 的计算不均|自回归因果风险待验证，暂缓|
|MoE / ST-MoE|[ST-MoE: Designing Stable and Transferable Sparse Expert Models](https://arxiv.org/abs/2202.08906)|Barret Zoph 等，17 Feb 2022|关注路由稳定和迁移，需额外正则调优|旧路由具备 z-loss，需单独消融|
|MoE / Mixtral|[Mixtral of Experts](https://arxiv.org/abs/2401.04088)|Albert Q. Jiang 等，8 Jan 2024|稀疏 Top-2 提供多专家组合，权重常驻仍耗内存|A6 只对照局部机制|
|注意力 / MQA|[Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150)|Noam Shazeer，6 Nov 2019|跨头共享单组 KV 减少带宽，容量更受限|kv_heads=1 可配，未做规模实验|
