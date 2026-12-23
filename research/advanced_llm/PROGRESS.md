# Advanced LLM 进度

**2026-12-24。首轮工程 PASS WITH LIMITATIONS。能力晋级 BLOCKED。** 运行 [架构入口](ARCHITECTURE.md)，核对 [完整指标](BENCHMARK_RESULTS.md)、[同题比较](EVALUATION.md)、[审计与测试](OPTIMIZATION_LOG.md) 和 [保留决策](DECISIONS.md)。本地分支 advanced-llm，main 维持 f0e815c。未推送、未合并或发布权重。

## 已完成的可恢复节点

|方向|已验证范围|下一步|
|---|---|---|
|清单、基线|[原任务](../PROGRESS.md) 的 196 行全部核对，127 初筛、67 专项复核、2 深审。011–013 新增训练预算、掩码、检查点证据|按原队列接续 014 OpenLM，不能将初筛计入深审|
|来源|[Qwen4](QWEN_RESEARCH.md)、[DeepSeek](DEEPSEEK_RESEARCH.md)、[31 篇论文](PAPERS_DATABASE.md)、[23 个仓库条目](GITHUB_DATABASE.md)、[15 个模型或转换发布及 4 份数据卡](HF_MODEL_DATABASE.md)、[17 项官方文章与研究](TECH_BLOG_DATABASE.md)|明确缺失全文、受限权重、维护入口变更和统计口径，按新证据增补|
|配置与架构|[配方](HYPERPARAMETERS.md)、[注意力](ATTENTION_RESEARCH.md)、[MoE](MOE_RESEARCH.md)、[残差](RESIDUAL_RESEARCH.md)，A0–A8 训练和 CPU 搜索 4 个组合|按同激活量和计算预算分离变量，补不同深度 GDN 占比、容量与位置的消融|
|长窗|[五种原生 12K](LONG_CONTEXT_RESEARCH.md) 均训练四步，逐题均为 0/10|停留 L1，加训练独立实体绑定和真实文档后验证分位置检索。未进入 32K 及以上训练|
|短程对照|[A1 第 2、4 步](PAIRED_RECALL.md) 各 56 题。两个检查点在 20 Token 直接抄写均为 0/8，换值后无成对回答变化。原长题 10 条正文均可无损重新编码|不能据此定位为长程衰减。先对比原生续写与聊天模板，补独立训练对照|
|推理与文档|[推理](REASONING_RESEARCH.md) 三模式和后训练探针，[离线网页](WEB_UNDERSTANDING.md) 来源定位与多文档题，[A9](TRAINING_STRATEGIES.md) BASE 接 SFT 真实运行|优先处理过程正确性和遗忘，不扩大未验证的合成采样|
|分布式|[两 Rank Gloo](DISTRIBUTED.md) 不等标签、空监督、梯度和参数更新|多卡 NCCL 与专家并行未验，不在单卡脚本启用|
|跨模型|本机 Qwen3-0.6B 和 A9 同题，已保存失败。GPT、Claude 无实答|有版本、授权和相同协议的真实回答到位后才报告差值|
|推理精度|[显式后端](ARCHITECTURE.md) 已验证。A9 在 BF16 切换后端时 13 / 109 个回答发生变化，未改变得分|扩大分块一致性验证，暂不放行高精度推理|

## 下一轮优先级

1. 使用独立实体、数值和新模板，先比较原生续写和聊天指令下的短复制与二选一。生成结果保留原始 Token 及文本，以区分无效字节与真实输出相同。已公开题目禁止回填训练。
2. 使用固定 A1 配方，先比较有无通用语料回放的独立 SFT，两组保持相同监督量与总预算。保留中文基线，分离网页采集、模型阅读和工具联网。
3. 在 12K 训练数据中增加有明确依赖的完整文档。独立冻结材料、题型与实体切分。验证 A1 后再比较 A3 与 A5。优先定位索引候选遗漏或信息丢失，再做内核优化。
4. 保持原有每两小时一次的本地研究任务。按 [计划](MASTER_PLAN.md) 记录真实结果，单项阻塞则继续其他工作。不重复运行已完成基线，不自动将测试模型晋级。
