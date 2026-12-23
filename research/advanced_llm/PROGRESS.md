# Advanced LLM 进度

**2026-12-24。首轮工程 PASS WITH LIMITATIONS。能力晋级 BLOCKED。** 运行 [架构入口](ARCHITECTURE.md)，核对 [完整指标](BENCHMARK_RESULTS.md)、[同题比较](EVALUATION.md)、[审计与测试](OPTIMIZATION_LOG.md) 和 [保留决策](DECISIONS.md)。本地分支 advanced-llm，main 维持 f0e815c。未推送、未合并或发布权重。

## 已完成的可恢复节点

|方向|已验证范围|下一步|
|---|---|---|
|清单、基线|[原任务](../PROGRESS.md) 的 196 行全部核对，124 初筛、70 专项复核、2 深审。014–016 新增分片游标、标签构造和梯度缩放证据|按原队列接续 017 Transformers + Trainer，不能将初筛计入深审|
|来源|[Qwen4](QWEN_RESEARCH.md)、[DeepSeek](DEEPSEEK_RESEARCH.md)、[31 篇论文](PAPERS_DATABASE.md)、[23 个仓库条目](GITHUB_DATABASE.md)、[15 个模型或转换发布及 4 份数据卡](HF_MODEL_DATABASE.md)、[17 项官方文章与研究](TECH_BLOG_DATABASE.md)|明确缺失全文、受限权重、维护入口变更和统计口径，按新证据增补|
|配置与架构|[配方](HYPERPARAMETERS.md)、[注意力](ATTENTION_RESEARCH.md)、[MoE](MOE_RESEARCH.md)、[残差](RESIDUAL_RESEARCH.md)，A0–A8 训练和 CPU 搜索 4 个组合|按同激活量和计算预算分离变量，补不同深度 GDN 占比、容量与位置的消融|
|长窗|[五种原生 12K](LONG_CONTEXT_RESEARCH.md) 均训练四步，逐题均为 0/10|停留 L1，加训练独立实体绑定和真实文档后验证分位置检索。未进入 32K 及以上训练|
|短程对照|[A1 第 2、4 步](PAIRED_RECALL.md) 短抄写均为 0/8。[独立监督和回放](PROMPT_COPY.md) 后，两组在 128 个新值上均能直接抄写。固定证据只换问题，合成回放 21/64 对全对，LCCC 回放 3/64|同模板抄写有进展，尚未可靠利用问题选取证据。两组改写 0/32，12K 0/24，固定中文 0/15|
|语言保留|[同一聊天起点](PROMPT_COPY.md) 的 LCCC 验证 CE 为 15.448。追加同量训练后，合成回放 17.845，LCCC 回放 10.551，均高于父模型 9.433|单种子取舍。未改默认训练或晋级，保留所有失败|
|推理与文档|[推理](REASONING_RESEARCH.md) 三模式和后训练探针，[离线网页](WEB_UNDERSTANDING.md) 来源定位与多文档题，[A9](TRAINING_STRATEGIES.md) BASE 接 SFT 真实运行|优先处理过程正确性和遗忘，不扩大未验证的合成采样|
|分布式|[两 Rank Gloo](DISTRIBUTED.md) 不等标签、空监督、梯度和参数更新|多卡 NCCL 与专家并行未验，不在单卡脚本启用|
|跨模型|本机 Qwen3-0.6B 和 A9 同题，已保存失败。GPT、Claude 无实答|有版本、授权和相同协议的真实回答到位后才报告差值|
|推理精度|[显式后端](ARCHITECTURE.md) 已验证。A9 在 BF16 切换后端时 13 / 109 个回答发生变化，未改变得分|扩大分块一致性验证，暂不放行高精度推理|

## 下一轮优先级

1. 区分“按实体选值”和“复制特定位置”。用新材料平衡实体顺序、目标位置和多种问题措辞，分开计位置偏好、两问全对、同义改写和域外迁移。固定开发题与补验题均禁止回填训练。
2. 保持核心问答和总目标量，增加多个种子与更丰富的回放来源，对照未见文档。先检验短距离双向选值和通用损失，再追加文档长度。不要重复运行已经固定的抄写实验。
3. 在 12K 训练数据中增加有明确依赖的完整文档。独立冻结材料、题型与实体切分。验证 A1 后再比较 A3 与 A5。优先定位索引候选遗漏或信息丢失，再做内核优化。
4. 保持原有每两小时一次的本地研究任务。按 [计划](MASTER_PLAN.md) 记录真实结果，单项阻塞则继续其他工作。不重复运行已完成基线，不自动将测试模型晋级。
