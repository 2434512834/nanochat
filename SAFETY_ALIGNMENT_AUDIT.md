# Phase 14 安全行为训练审计

main，HEAD 969605f505095606950f5ed4fa35be52d92606be。开始时 git status --short 共 920 行，包括已修改、删除和未跟踪文件。工作期间其他任务也在更新共享续训代码。未重置工作树，未恢复用户删除的报告。AGENTS.md、回归规范和用户指定资料按当前文件或 HEAD 查阅。对 nanochat、scripts、tests、runs、data、eval 的 Python 与 JSON 关键词检索命中 567 个文件，按入口与调用关系复核关键路径。WSL 初始相关基线 114 项通过。

|环节|原状|本次边界|
|---|---|---|
|协议|chat_protocol 的 System 采用双 user 边界，工具输出有独立区间|保留序列化、词表、推理接口和检查点协议|
|数据|evidence_tasks 有证据和反事实，缺少统一多行为配方|合成四分区，训练视图按父样本绑定，禁止将终测用作调参依据|
|监督|chat_sft_core 与 distill_train 共用原生分词和聊天格式|用 stage_train 的 response_ce 仅监督末轮，普通 SFT 不变|
|偏好与奖励|已有偏好目标、冻结读出头和 GRPO|传入选定数据，开放问题不使用精确匹配奖励，读出头保持隔离|
|采样和恢复|stage_train → encode_row → StageExample → AgentCurriculum / policy → checkpoint_manager|只为显式 safety_metadata 添加身份和难度，RLVR 验证调用传递 validation|
|评测|fixed_scoring 前缀原本就是诊断量，未发现前缀直接计为正确|扩展行为标签，保留原计分，增加待复核标识和独立全文评测|
|门禁|strict_run、training_cycle 有原有门禁|独立安全入口复用 promotion.improves、faithfulness_review.prepare，无发布权限，不改变原晋级规则|

## 变更前风险和验收范围

检验反向梯度、空监督、精确中断、分区污染、角色边界、非有限值、采样顺序和无信号更新。CUDA 使用同设备对照，未改 Stream 或 KV 逻辑。采样、数据、恢复、数值与性能见测试及基准报告。多卡通信和跨设备精确相等未验收。新增风险包括小模板复用、凭记忆输出参考句、无效生成造成错误率分母过小、同一工作树并发更新。合成数据无法授权真实访问，模型行为不能代替账户隔离。未新增推理拦截器、应用平台、外部服务或特殊 token。
