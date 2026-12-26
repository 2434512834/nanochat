# 工程文章与公开研究数据库

**优先做三个可证伪的实验。** 对长度不等的微批核对整窗梯度，对网页分段分开测证据召回和答案引用，对推理模型在相同总计算预算下比较单答与多次尝试。三项分别针对训练正确性、事实可追溯性和推理收益。

基准为 advanced-llm 的 f0e815c 及保留工作区。2026-12-23 UTC 查阅官方正文与现有入口。共 17 项，涵盖九类指定来源，另列阿里云对 Qwen 前代的工程说明。日期按刊载页首发日，DeepSeek 两项采用 arXiv 首版日期。最后一列表示实际查到的证据，未在本轮复现实验或运行上游代码。原文的硬件、任务与模型不同，不能将文中数值直接作为 NanoChat 的预期收益。

## 训练、推理与数据处理证据

| 来源与首发 | 分类与原文 | 原理、优势及限制 | 本地差距与引入建议 | 已核对 |
|---|---|---|---|---|
| NVIDIA · 2025-07-01 | 低精度 · [FP8 张量与分块缩放](https://developer.nvidia.com/blog/?p=102820) | 每张量共用尺度便于融合。少量离群值可能挤占数值范围，细分尺度又增加元数据和内核约束。 | [现有 FP8](../../nanochat/fp8.py) 是张量级动态缩放。先在支持硬件上分层统计饱和、零值、梯度误差和更新范数，再考虑分块。 | 原文、实现 |
| NVIDIA · 2026-02-02 | 专家并行 · [Hybrid-EP 分发与合并](https://developer.nvidia.com/blog/optimizing-communication-for-mixture-of-experts-training-with-hybrid-expert-parallel/) | 对专家分发、合并做流水处理，按拓扑使用 NVLink 与 RDMA。可重叠部分传输，效果依赖专家负载和网络。 | [本地专家](../../nanochat/training_routes/experts.py) 采用 all_to_all_single。固定路由和分片，测跨节点字节、慢 rank 等待和专家失衡下的吞吐。 | 原文、实现 |
| Hugging Face · 2024-10-16 | 损失归一 · [梯度累积与有效标签数](https://huggingface.co/blog/gradient_accumulation) | 未加权 token 任务先求窗口总损失，再除窗口有效标签总数。修正不等长微批的偏置，需要全局分母。 | [本地 SFT](../../scripts/chat_sft.py) 另有区域权重，分母应按有效权重求和。与单次拼接批比较完整梯度和更新，含一侧全空。 | 原文、实现 |
| Hugging Face · 2025-07-08 | 位置与调度 · [SmolLM3 的 NoPE 和分阶段训练](https://huggingface.co/blog/smollm3) | 每第四层去掉旋转位置编码，并研究长上下文、数据与调度。提供小模型消融线索，多项改变不宜同时迁移。 | [位置模块](../../advanced_llm/position.py) 有 NoPE 分支。先固定阶段、配比和推理预算，单独对照全 RoPE 与指定层 NoPE。 | 原文、实现 |
| Hugging Face · 2026-12-04 | 混合推理 · [Qwen4 部署观察](https://huggingface.co/blog/qwen4) | 介绍 GDN、稀疏检索、表卸载与草稿解码。可区分请求阶段的瓶颈，量化及批量会改变速度。 | 文中约 3.8B 激活与 [官方卡](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/README.md) 的 3B 表述不同。差异口径未核定，保留两值，另算实际触达参数、总表和 MTP。 | 原文、模型卡 |
| PyTorch · 2022-03-14 | 分布式训练 · [FSDP 参数与状态分片](https://pytorch.org/blog/introducing-pytorch-fully-sharded-data-parallel-api/) | 按需收集参数，分摊梯度和优化器状态，降低常驻占用。通信、重建和卸载有额外成本。 | [分布式验证范围](DISTRIBUTED.md) 与生产 FSDP2 不同。先证明每层分片边界、状态恢复和跨 rank 更新一致。该文为早期 API。 | 原文、历史方案 |
| PyTorch · 2024-06-12 | 异步恢复 · [分布式异步检查点](https://pytorch.org/blog/reducing-checkpointing-times/) | 把 CPU 数据持久化移出训练关键路径。训练和保存线程的 collective 可能互相等待，文中使用独立进程组。 | [本地保存](../../advanced_llm/checkpoint.py) 需与后台完成事件分开验收。分别测阻塞、最终落盘、同时保存、单 rank 失败和恢复后下一步。 | 原文、接口对照 |
| Qwen Team · 2025-04-29 | 推理训练 · [Qwen3 思考模式融合](https://qwenlm.github.io/blog/qwen3/) | 分离长推理冷启动、推理强化学习、模式融合和通用强化学习。可研究短答与复杂推理的切换，阶段数据和成本不同。 | [本地推理数据](../../advanced_llm/reasoning.py) 规模小。用相同题族的独立数字与改述测模式切换、答案质量和超预算率。 | 原文、实现 |
| 阿里云 · 2026-08-27 | 前代架构 · [Qwen3.8-Flash-Next 工程说明](https://www.alibabacloud.com/blog/qwen3-8-flash-next-a-new-architecture-towardsultimate-cost-efficiency_603501) | 讨论 GDN 与 QSA 交错、四分支残差、查表及 Muon 优化。混合状态有潜在效率收益，也引入表带宽和优化器分组问题。 | [版本核对](QWEN_RESEARCH.md) 区分前代与 Qwen4。先冻结其余变量做独立消融，不能推导 Qwen4 的专有训练超参。 | 原文、前代报告 |
| DeepSeek-AI · 2024-12-27 | 模型训练 · [DeepSeek-V3 技术报告](https://arxiv.org/abs/2412.19437) | 讨论潜在压缩、路由负载均衡、多 token 预测及 FP8。激活稀疏可降低部分计算，总权重和跨卡传输仍在。 | [本地 MoE](../../nanochat/training_routes/experts.py) 的选择偏置单测时需固定路由输出，再对比每步负载、丢弃和专家梯度。 | 报告、实现 |
| DeepSeek-AI · 2025-12-02 | 稀疏检索 · [DeepSeek-V3.2 技术报告](https://arxiv.org/html/2512.02556v1) | 先以密集分布监督索引器，接着在稀疏集合对齐。可降低主计算，但候选遗漏会被条件归一化掩盖。 | [索引监督](../../nanochat/attention/indexer_loss.py) 已分全量与选中支持。逐距离记录候选召回、概率质量、KL 及答案，另查 [实际访存](DEEPSEEK_RESEARCH.md)。 | 报告、实现 |
| Google Research · 2021-03-25 | 长上下文 · [ETC 与 BigBird 稀疏连接](https://research.google/blog/constructing-transformers-for-longer-sequences-with-sparse-attention-methods/) | 局部窗口、全局位置和随机远距连接增加信息路径。离散访问不一定适应 GPU，双向设计须另加因果约束。 | [本地 QSA](../../nanochat/attention/qsa.py) 是学习选块。用等候选量的静态稀疏对照，验证无未来信息、文档隔离和多针召回。 | 原文、实现 |
| Google Research · 2023-09-21 | 蒸馏 · [逐步解释与标签联合监督](https://research.google/blog/distilling-step-by-step-outperforming-larger-language-models-with-less-training-data-and-smaller-model-sizes/) | 将经选择的解释作为额外监督任务，可能提升有限标签下的样本效率。错误解释也会进入学生。 | [蒸馏入口](../../scripts/stage_train.py) 的回答或 logits 监督不能自动证明过程正确。只取授权且可验证步骤，与答案单训按监督 token 配平。 | 原文、实现 |
| Meta Engineering · 2024-08-05 | 集群通信 · [RoCE 网络与任务放置](https://engineering.fb.com/2024/08/05/data-center-engineering/roce-network-distributed-ai-training-at-scale/) | 并行通信模式要与网络层次匹配。协调放置可减少拥塞，但受拓扑、链路故障和集群碎片影响。 | [当前分布式范围](DISTRIBUTED.md) 不覆盖生产网络。记录节点映射、集合通信时延分位数、慢节点与重试，不用本机 Gloo 推算 RDMA。 | 原文、范围核对 |
| Anthropic · 2024-09-19 | 网页检索 · [Contextual Retrieval](https://www.anthropic.com/research/contextual-retrieval) | 为每段补充文档内定位说明，再建向量与 BM25 索引并可重排。可改善脱离上下文的段落召回，新增成本且说明可能有误。 | [本地网页评测](../../advanced_llm/web_eval.py) 直接核原文引用。将生成说明仅放检索字段，比较裸段、补上下文和重排，分别测召回与引用准确率。 | 原文、实现 |
| Anthropic · 2025-03-27 | 推理可靠性 · [语言模型内部路径案例研究](https://www.anthropic.com/research/tracing-thoughts-language-model) | 研究案例表明，表述合理的解释可能迎合提示。内部归因有助于识别这种现象，有限案例不能推广到所有模型。 | [本地题族](../../advanced_llm/reasoning.py) 可构造错误草稿与反事实对。盲测金标不变的误导提示和条件已变的改题，分别记录纠错与错误附和。 | 原文、行为实验设计 |
| OpenAI · 2024-09-12 | 推理预算 · [Learning to Reason with LLMs](https://openai.com/index/learning-to-reason-with-llms/) | o1 的研究分别考察强化学习预算和推理计算，单次命中率与多样本共识分列。增加推理预算会增加延迟，不能由生成长度判断正确性。 | [本地评测](../../advanced_llm/reason_eval.py) 先比较固定总预算下单次、重试和纠错，保留每次失败、实际 token 和耗时。闭源训练细节未知。 | 原文、实现 |

## 将研究结论转成验收条件

1. **累积窗口。** 取有效监督量分别为 1、7 和 0 的微批，固定权重、顺序和 dropout。用拼接批的目标加权总损失除以权重和作为对照，比较所有梯度、优化器状态和参数更新。全窗口都为零时单独检查无更新、无学习率推进。跨 rank 测试另查各 rank 的归约因子，避免把单进程正确性外推。
2. **检索与来源。** 固定 URL 快照、分段、测试题、候选数和送入模型的总 token。先量金标段是否进入候选，再量答案、引用跨度和冲突处理。上下文说明与原文物理分离，生成的说明没有来源资格。对包含恶意指令、同名实体、跨页反例和不可回答问题的样本保留失败记录。[网页入口与边界](../../实验报告/前沿研究/WEB_UNDERSTANDING.md)
3. **推理预算。** 固定题目版本、提示、模型权重和随机种子集合，逐档限制全部尝试的 token 总量，计入验证与重试。分别报告单次命中、实际投票、候选中存在正确答案的上界、无效输出、耗时和成本。只有验证器可独立选出正确答案时，候选上界才可能转为可用收益。[推理实现范围](REASONING_RESEARCH.md)

OpenAI 的 o1 结果只说明特定公开评测中的行为。Anthropic 的检索系统与可解释性案例属于不同任务。两者均未给出可直接恢复 GPT 或 Claude 全部内部训练的材料。未取得同题、同计费与解码约束下的独立输出，当前无法量化 NanoChat 与这些模型的能力差距。
