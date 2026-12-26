# A01–A30 开发与验收计划

基线为 main@969605f505095606950f5ed4fa35be52d92606be，和本地 github/main 相差 0 个提交。启动时 126 个已修改、127 个未跟踪条目，既有实验、权重、输出及未提交改动保留。对已有改动和受保护文件做只读 SHA256 比对。WSL Linux，Python 3.12.3，torch 2.9.1+cu128，CUDA 12.8，4060 Ti，pytest 8.4.2，tiktoken 0.11.0，pyarrow 21。已查仓库审计规范及列出的八份资料。仅获得粘贴任务书，链接所指 31KB 附件不可见，逐项口径以粘贴的清单和边界为准。

## 修改前分析

- 已确认有训练、评测、中文技能、图片路径及多种训练目标。缺独立四包及指定无通信规划入口。怀疑环节间身份、掩码或计量断链，按实测认定。只增加兼容调用，不重写已有实验。
- A01–05、15–16、24 计划在 scripts/{corpus_release,blind_compare,grounded_answer}.py、nanochat/corpus、eval 下补充。JSONL → 严格解析 → 规范化与跨集泄漏检查 → Parquet → dataset → BASE → MID → SFT → 发布检查点 → 评测。防输入变化、静默丢弃、预算超限、恢复错父、答案泄漏和 HTML 注入。
- A06–14 在 data/zh_skills、nanochat/training_routes、scripts 补充。样本 → 分词与监督掩码 → GPT 或适配层 → 已有损失 → 反传 → 优化器 → 恢复。检查全空监督、无效值、权重极端、条件泄漏、梯度与真实更新。
- A17–18 以 scripts/probe_native_context、已有推理和效率入口为基线。模型配置 → RoPE → attention/FFN/专家 → 量化 → 生成。先查内存、真实后端和上下文边界，性能结论须同条件 A/B。
- A19–23 在 nanochat/multimodal、configs/multimodal 增加独立包。媒体 → 处理器 → 编码 → 投影 → GPT → 目标 → 生成；兼容既有 vision.py。防标签错位、缓存错位、越界、缺失模态及文本路径依赖污染。
- A25–29 在 nanochat/distributed、scripts/distributed_plan.py、configs/distributed 实施。配置 → 拓扑 → 资源分片 → 通信顺序 → 恢复校验。只运行单进程无通信 CPU 静态验证，运行时保护保留。
- A30 对所有新增入口配独立 tests，并记录正常、边界、异常、数值、反传、参数及优化器状态、文件损坏与重试、真实短训/推理。按适用性核对九类历史风险。禁用用户 Agent 功能及其测试，不运行多 Rank 或任何进程组，不提交或推送。产物仅新目录，禁止改动历史结果。

## 逐项排期

|编号|模块|已有路径|目标|候选入口|
|---|---|---|---|---|
|A01|数据身份|corpus.registry、dataset|读取路径与源字节及记录关联|scripts.corpus_release|
|A02|中文数据工程|zh_skills、text_signals|分类去重配比并发布分片|scripts.corpus_release|
|A03|智能评测|fixed_scoring、near_overlap|隔离答案与预测、校验盲测|scripts.blind_compare|
|A04|基础模型训练|base_train|短训与预算核验|scripts.lifecycle_smoke|
|A05|训练生命周期|stage_pipeline、mid_train、chat_sft|父链与有效状态复核|scripts.lifecycle_smoke|
|A06|指令泛化|zh_skills|交叉留出|scripts.zh_curriculum|
|A07|组合推理|reasoning|多步和过程目标|scripts.reasoning_curriculum|
|A08|四档精简|control、GPT|控制及保真|scripts.zh_curriculum|
|A09|持续学习|training_routes.continual|动态回放|scripts.zh_replay|
|A10|中文知识与编程|zh_skills|知识数学代码|scripts.zh_specialists|
|A11|开源模型适配|qwen_train|多轮仅助手监督与量化微调|scripts.qwen_train|
|A12|知识蒸馏|stage_objectives|13K 学生迁移与验证|scripts.distill_train|
|A13|偏好学习|training_routes.preference|五种目标真实更新|scripts.chat_dpo|
|A14|强化学习|advantages、policy|可验证奖励与组优势|scripts.rlvr_train|
|A15|自我纠错|self_improve、rank_replies|候选验证及重写|scripts.grounded_answer|
|A16|知识检索|eval.retrieval|本地向量召回及出处|scripts.grounded_answer|
|A17|长上下文|probe_native_context|分档原生上下文更新及推理|scripts.probe_native_context|
|A18|模型效率|ffn、latent_moe、fp8|实测注意力与量化路径|scripts.bench_attention|
|A19|图片|vision.VisionEncoder|独立处理与训练推理|nanochat.multimodal.image|
|A20|视觉|vision_chat|图文、OCR 与问答|nanochat.multimodal.vision|
|A21|音频|缺独立入口|声学和转写|nanochat.multimodal.audio|
|A22|视频|缺独立入口|解码、时序及对齐|nanochat.multimodal.video|
|A23|多模态融合|GPT 图片槽|通用投影与联合训练|nanochat.multimodal.fusion|
|A24|统一评测|eval_matrix|逐模型对比及离线 HTML|scripts.blind_compare|
|A25|分布式静态优化|distributed.runtime|参数约束|scripts.distributed_plan|
|A26|分布式拓扑|distributed.topology|多维规划|scripts.distributed_plan|
|A27|分布式通信|distributed.reducer|顺序及归约|scripts.distributed_plan|
|A28|分布式恢复|distributed.archive|分片与恢复|scripts.distributed_plan|
|A29|分布式验收|distributed_acceptance|无通信矩阵|scripts.distributed_plan|
|A30|全项目回归|tests、历史审计|定向回归与归档|pytest|
