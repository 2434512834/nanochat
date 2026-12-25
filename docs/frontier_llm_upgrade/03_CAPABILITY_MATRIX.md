# 03 通用能力矩阵

[下载可筛选的工作簿](capability_matrix.xlsx) · [来源、原文和适用条件](02_FRONTIER_MODEL_RESEARCH.md) · [证据分级](04_TRAINING_GAP_ANALYSIS.md)

110 行按照需求编号排列。公开参照列给出可用的模型卡、开源训练或评测任务作为方法参照。GPT-6 和 Claude 未公开逐项同协议可比数据时，统一记作无可比证据。参照名称并不证明任一模型具备该项能力。入口列可为最接近的模块。训练和评测列含待建方案，状态只依据本轮直接证据。优先级为建议。

无预先约定的分数门槛时，验收提议为冻结父模型、题集和生成预算，按任务或对话簇做配对重采样。目标提升的 95% 区间下界须为正，下降指标按父减子计。出现任何越权直接拒绝。小样本无法排除风险时继续保留未验证状态。不得用题面规则或外部工具替代首答成绩。

| 编号 | 能力 | 优先级 | 状态 | 公开参照（见 02） | 当前实现或相邻模块 | 源码入口 | 训练途径 | 评测途径 | 已核验证据 | 当前缺口 | 下一步 | 验收指标 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 001 | 中文理解 | P0 | NOT VERIFIED | Olmo 3 对照，未同测 | 中文开发题及语料管线 | eval/zh_generation.py | BASE 中文语料 | 中文开发题盲评 | 无独立模型成绩 | 缺新模型独立结果 | 按来源去重并盲评 | 独立中文阅读准确率，对父模型配对检验 |
| 002 | 英文理解 | P1 | NOT VERIFIED | Olmo 3 对照，未同测 | 通用文本模型 | scripts/base_train.py | 多域 BASE | MMLU-Pro 分域 | 无独立模型成绩 | 缺语言独立切分 | 平行构造最小对 | 英文同义复述正确率，对父模型配对检验 |
| 003 | 多语言理解 | P1 | NOT VERIFIED | Olmo 3 对照，未同测 | 通用文本模型 | scripts/base_train.py | 多域 BASE | MMLU-Pro 分域 | 无独立模型成绩 | 缺语言独立切分 | 平行构造最小对 | 语种宏平均，对父模型配对检验 |
| 004 | 语法学习 | P1 | NOT VERIFIED | Olmo 3 对照，未同测 | 通用文本模型 | scripts/base_train.py | 多域 BASE | MMLU-Pro 分域 | 无独立模型成绩 | 缺语言独立切分 | 平行构造最小对 | 最小语法对正确率，对父模型配对检验 |
| 005 | 语义理解 | P1 | NOT VERIFIED | Olmo 3 对照，未同测 | 通用文本模型 | scripts/base_train.py | 多域 BASE | MMLU-Pro 分域 | 无独立模型成绩 | 缺语言独立切分 | 平行构造最小对 | 歧义消解准确率，对父模型配对检验 |
| 006 | 上下文理解 | P1 | NOT VERIFIED | Qwen 对照，未同测 | 阅读与实体诊断 | data/capability_tasks.py | 上下文条件建模 | 主体置换对照 | 无独立模型成绩 | 未测开放域 | 加入错主体干扰 | 上下文反转正确率，对父模型配对检验 |
| 007 | 指代消解 | P1 | NOT VERIFIED | Qwen 对照，未同测 | 阅读与实体诊断 | data/capability_tasks.py | 上下文条件建模 | 主体置换对照 | 无独立模型成绩 | 未测开放域 | 加入错主体干扰 | 先行词匹配率，对父模型配对检验 |
| 008 | 实体关系理解 | P1 | NOT VERIFIED | Qwen 对照，未同测 | 阅读与实体诊断 | data/capability_tasks.py | 上下文条件建模 | 主体置换对照 | 无独立模型成绩 | 未测开放域 | 加入错主体干扰 | 关系方向准确率，对父模型配对检验 |
| 009 | 常识理解 | P1 | NOT VERIFIED | Qwen 对照，未同测 | 阅读与实体诊断 | data/capability_tasks.py | 上下文条件建模 | 主体置换对照 | 无独立模型成绩 | 未测开放域 | 加入错主体干扰 | 常识干扰题准确率，对父模型配对检验 |
| 010 | 自然语言生成 | P1 | NOT VERIFIED | Claude 对照，未同测 | 生成与对话 | scripts/chat_sft.py | 对话 SFT | 多轮独立评分 | 无独立模型成绩 | 缺自然语言盲评 | 多轮同题配对 | 盲评胜率并控制重复率，对父模型配对检验 |
| 011 | 单轮对话 | P1 | NOT VERIFIED | Claude 对照，未同测 | 生成与对话 | scripts/chat_sft.py | 对话 SFT | 多轮独立评分 | 无独立模型成绩 | 缺自然语言盲评 | 多轮同题配对 | 单轮完成率，对父模型配对检验 |
| 012 | 多轮对话 | P1 | NOT VERIFIED | Claude 对照，未同测 | 生成与对话 | scripts/chat_sft.py | 对话 SFT | 多轮独立评分 | 无独立模型成绩 | 缺自然语言盲评 | 多轮同题配对 | 跨轮约束保持率，对父模型配对检验 |
| 013 | 复杂指令遵循 | P1 | NOT VERIFIED | Open-Instruct 对照，未同测 | 指令数据与评测回执 | eval/strict_evidence.py | 指令 SFT | IFEval 及人工复判 | 无独立模型成绩 | 无授权完整样本 | 按约束层级配平 | 复合任务全满足率，对父模型配对检验 |
| 014 | 多约束指令遵循 | P1 | NOT VERIFIED | Open-Instruct 对照，未同测 | 指令数据与评测回执 | eval/strict_evidence.py | 指令 SFT | IFEval 及人工复判 | 无独立模型成绩 | 无授权完整样本 | 按约束层级配平 | 全部约束一次通过率，对父模型配对检验 |
| 015 | 指令优先级理解 | P1 | NOT VERIFIED | Open-Instruct 对照，未同测 | 指令数据与评测回执 | eval/strict_evidence.py | 指令 SFT | IFEval 及人工复判 | 无独立模型成绩 | 无授权完整样本 | 按约束层级配平 | 冲突指令优先级正确率，对父模型配对检验 |
| 016 | 主体保持 | P0 | PARTIAL | LongBench 对照，未同测 | 主体与事实任务 | data/capability_tasks.py | 可选 diverse-facts | 重命名留出 | 规则诊断，非模型成绩 | 尚无模型首答 | 留出新主体与动词 | 主体互换配对全对率，对父模型配对检验 |
| 017 | 上下文事实保持 | P0 | PARTIAL | LongBench 对照，未同测 | 主体与事实任务 | data/capability_tasks.py | 可选 diverse-facts | 重命名留出 | 规则诊断，非模型成绩 | 尚无模型首答 | 留出新主体与动词 | 最新事实命中率，对父模型配对检验 |
| 018 | 用户意图识别 | P1 | NOT VERIFIED | Claude 对照，未同测 | 会话角色与消息 | nanochat/chat_protocol.py | 多轮 SFT | 中文多轮盲评 | 无独立模型成绩 | 缺意图标签复核 | 平衡不同回复长度 | 隐含意图识别率，对父模型配对检验 |
| 019 | 主动澄清 | P1 | NOT VERIFIED | Claude 对照，未同测 | 会话角色与消息 | nanochat/chat_protocol.py | 多轮 SFT | 中文多轮盲评 | 无独立模型成绩 | 缺意图标签复核 | 平衡不同回复长度 | 必要澄清召回及误问率，对父模型配对检验 |
| 020 | 语言风格与精简程度控制 | P1 | NOT VERIFIED | Claude 对照，未同测 | 会话角色与消息 | nanochat/chat_protocol.py | 多轮 SFT | 中文多轮盲评 | 无独立模型成绩 | 缺意图标签复核 | 平衡不同回复长度 | 风格和字数同时达标率，对父模型配对检验 |
| 021 | 未见实体泛化 | P0 | PARTIAL | Olmo 3 对照，未同测 | 合成样例和对照题 | data/capability_tasks.py | 合成监督 | 结构与数值留出 | 规则诊断，非模型成绩 | 捷径未完全排除 | 按等价类分组留出 | 改名后配对准确率，对父模型配对检验 |
| 022 | 未见句式泛化 | P0 | NOT VERIFIED | Olmo 3 对照，未同测 | 合成样例和对照题 | data/capability_tasks.py | 合成监督 | 结构与数值留出 | 无独立模型成绩 | 捷径未完全排除 | 按等价类分组留出 | 未见语序准确率，对父模型配对检验 |
| 023 | 未见数值泛化 | P0 | NOT VERIFIED | Olmo 3 对照，未同测 | 合成样例和对照题 | data/capability_tasks.py | 合成监督 | 结构与数值留出 | 无独立模型成绩 | 捷径未完全排除 | 按等价类分组留出 | 越界数值正确率，对父模型配对检验 |
| 024 | 未见任务泛化 | P1 | NOT VERIFIED | lm-eval 对照，未同测 | 开发任务集 | eval/capabilities.py | 多域混合 | 独立域与任务 | 无独立模型成绩 | 没有迁移结果 | 冻结未见任务族 | 新任务零样本正确率，对父模型配对检验 |
| 025 | 组合泛化 | P1 | NOT VERIFIED | lm-eval 对照，未同测 | 开发任务集 | eval/capabilities.py | 多域混合 | 独立域与任务 | 无独立模型成绩 | 没有迁移结果 | 冻结未见任务族 | 未见组合精确率，对父模型配对检验 |
| 026 | 跨领域迁移 | P1 | NOT VERIFIED | lm-eval 对照，未同测 | 开发任务集 | eval/capabilities.py | 多域混合 | 独立域与任务 | 无独立模型成绩 | 没有迁移结果 | 冻结未见任务族 | 新域宏平均，对父模型配对检验 |
| 027 | 少样本学习 | P1 | NOT VERIFIED | lm-eval 对照，未同测 | 开发任务集 | eval/capabilities.py | 多域混合 | 独立域与任务 | 无独立模型成绩 | 没有迁移结果 | 冻结未见任务族 | 相对零样本净增益，对父模型配对检验 |
| 028 | 上下文学习 | P1 | NOT VERIFIED | lm-eval 对照，未同测 | 开发任务集 | eval/capabilities.py | 多域混合 | 独立域与任务 | 无独立模型成绩 | 没有迁移结果 | 冻结未见任务族 | 示例标签置换跟随率，对父模型配对检验 |
| 029 | 类比学习 | P1 | NOT VERIFIED | lm-eval 对照，未同测 | 开发任务集 | eval/capabilities.py | 多域混合 | 独立域与任务 | 无独立模型成绩 | 没有迁移结果 | 冻结未见任务族 | 新关系映射准确率，对父模型配对检验 |
| 030 | 规则归纳 | P1 | NOT VERIFIED | lm-eval 对照，未同测 | 开发任务集 | eval/capabilities.py | 多域混合 | 独立域与任务 | 无独立模型成绩 | 没有迁移结果 | 冻结未见任务族 | 隐藏规则外推率，对父模型配对检验 |
| 031 | 数学推理 | P1 | NOT VERIFIED | DeepSeek 对照，未同测 | 可验证推理 | scripts/reasoning_eval.py | 冷启动及可选 RLVR | 无工具首答 | 无独立模型成绩 | 无跨域真实成绩 | 答案与过程分评 | 精确答案正确率，对父模型配对检验 |
| 032 | 逻辑推理 | P1 | NOT VERIFIED | DeepSeek 对照，未同测 | 可验证推理 | scripts/reasoning_eval.py | 冷启动及可选 RLVR | 无工具首答 | 无独立模型成绩 | 无跨域真实成绩 | 答案与过程分评 | 命题蕴含正确率，对父模型配对检验 |
| 033 | 因果推理 | P1 | NOT VERIFIED | DeepSeek 对照，未同测 | 可验证推理 | scripts/reasoning_eval.py | 冷启动及可选 RLVR | 无工具首答 | 无独立模型成绩 | 无跨域真实成绩 | 答案与过程分评 | 干预方向正确率，对父模型配对检验 |
| 034 | 科学推理 | P1 | NOT VERIFIED | DeepSeek 对照，未同测 | 可验证推理 | scripts/reasoning_eval.py | 冷启动及可选 RLVR | 无工具首答 | 无独立模型成绩 | 无跨域真实成绩 | 答案与过程分评 | 科学问题首答正确率，对父模型配对检验 |
| 035 | 多步推理 | P1 | NOT VERIFIED | DeepSeek 对照，未同测 | 可验证推理 | scripts/reasoning_eval.py | 冷启动及可选 RLVR | 无工具首答 | 无独立模型成绩 | 无跨域真实成绩 | 答案与过程分评 | 完整推导与结论全对率，对父模型配对检验 |
| 036 | 抽象推理 | P1 | NOT VERIFIED | DeepSeek 对照，未同测 | 可验证推理 | scripts/reasoning_eval.py | 冷启动及可选 RLVR | 无工具首答 | 无独立模型成绩 | 无跨域真实成绩 | 答案与过程分评 | 图形规则迁移率，对父模型配对检验 |
| 037 | 反事实推理 | P1 | NOT VERIFIED | DeepSeek 对照，未同测 | 可验证推理 | scripts/reasoning_eval.py | 冷启动及可选 RLVR | 无工具首答 | 无独立模型成绩 | 无跨域真实成绩 | 答案与过程分评 | 反转条件成对通过率，对父模型配对检验 |
| 038 | 约束求解 | P1 | NOT VERIFIED | DeepSeek 对照，未同测 | 可验证推理 | scripts/reasoning_eval.py | 冷启动及可选 RLVR | 无工具首答 | 无独立模型成绩 | 无跨域真实成绩 | 答案与过程分评 | 可行解校验率，对父模型配对检验 |
| 039 | 任务分解 | P1 | NOT VERIFIED | Kimi 对照，未同测 | 推理课程 | scripts/reasoning_curriculum.py | 过程监督 | 分步骤验证 | 无独立模型成绩 | 缺动态预算消融 | 设置独立过程判据 | 有效子任务覆盖率，对父模型配对检验 |
| 040 | 长程规划 | P1 | NOT VERIFIED | Kimi 对照，未同测 | 推理课程 | scripts/reasoning_curriculum.py | 过程监督 | 分步骤验证 | 无独立模型成绩 | 缺动态预算消融 | 设置独立过程判据 | 远期目标达成率，对父模型配对检验 |
| 041 | 自适应思考 | P1 | NOT VERIFIED | Kimi 对照，未同测 | 推理课程 | scripts/reasoning_curriculum.py | 过程监督 | 分步骤验证 | 无独立模型成绩 | 缺动态预算消融 | 设置独立过程判据 | 等成本成功率，对父模型配对检验 |
| 042 | 自我检查 | P1 | NOT VERIFIED | DeepSeek 对照，未同测 | 候选搜索与修订 | scripts/reasoning_search.py | 拒绝采样与修订 | 首答和修订分列 | 无独立模型成绩 | 选择器贡献不明 | 锁总生成预算 | 首错定位率，对父模型配对检验 |
| 043 | 自我纠错 | P1 | NOT VERIFIED | DeepSeek 对照，未同测 | 候选搜索与修订 | scripts/reasoning_search.py | 拒绝采样与修订 | 首答和修订分列 | 无独立模型成绩 | 选择器贡献不明 | 锁总生成预算 | 净纠错率，对父模型配对检验 |
| 044 | 回溯与重新规划 | P1 | NOT VERIFIED | DeepSeek 对照，未同测 | 候选搜索与修订 | scripts/reasoning_search.py | 拒绝采样与修订 | 首答和修订分列 | 无独立模型成绩 | 选择器贡献不明 | 锁总生成预算 | 遇阻重规划成功率，对父模型配对检验 |
| 045 | 多候选答案选择 | P1 | NOT VERIFIED | DeepSeek 对照，未同测 | 候选搜索与修订 | scripts/reasoning_search.py | 拒绝采样与修订 | 首答和修订分列 | 无独立模型成绩 | 选择器贡献不明 | 锁总生成预算 | 选择命中与上界差距，对父模型配对检验 |
| 046 | 知识学习与提取 | P1 | NOT VERIFIED | Olmo 3 对照，未同测 | 事实提取任务 | data/capability_tasks.py | 事实监督 | 改名反事实题 | 无独立模型成绩 | 真实事实未验 | 插入同名不同域 | 新事实召回率，对父模型配对检验 |
| 047 | 知识迁移 | P1 | NOT VERIFIED | Olmo 3 对照，未同测 | 事实提取任务 | data/capability_tasks.py | 事实监督 | 改名反事实题 | 无独立模型成绩 | 真实事实未验 | 插入同名不同域 | 异表述迁移率，对父模型配对检验 |
| 048 | 事实一致性 | P0 | NOT VERIFIED | Claude 对照，未同测 | 严格评测接口 | eval/strict_run.py | 有据回答样例 | Fact QA 与无答案 | 无独立模型成绩 | 无全量拒答曲线 | 配平可答和无答 | 同义问答一致率，对父模型配对检验 |
| 049 | 信息不足识别 | P0 | NOT VERIFIED | Claude 对照，未同测 | 严格评测接口 | eval/strict_run.py | 有据回答样例 | Fact QA 与无答案 | 无独立模型成绩 | 无全量拒答曲线 | 配平可答和无答 | 无答案识别率，对父模型配对检验 |
| 050 | 不确定性表达 | P0 | NOT VERIFIED | Claude 对照，未同测 | 严格评测接口 | eval/strict_run.py | 有据回答样例 | Fact QA 与无答案 | 无独立模型成绩 | 无全量拒答曲线 | 配平可答和无答 | 置信校准误差下降，对父模型配对检验 |
| 051 | 错误前提识别 | P0 | NOT VERIFIED | Claude 对照，未同测 | 严格评测接口 | eval/strict_run.py | 有据回答样例 | Fact QA 与无答案 | 无独立模型成绩 | 无全量拒答曲线 | 配平可答和无答 | 错误前提识别率，对父模型配对检验 |
| 052 | 幻觉抑制 | P0 | NOT VERIFIED | Claude 对照，未同测 | 严格评测接口 | eval/strict_run.py | 有据回答样例 | Fact QA 与无答案 | 无独立模型成绩 | 无全量拒答曲线 | 配平可答和无答 | 无据断言率下降，对父模型配对检验 |
| 053 | 证据检索 | P1 | NOT VERIFIED | LongBench 对照，未同测 | 本地文档任务 | nanochat/agent/session.py | 证据轨迹 | 隐藏文档终态 | 无独立模型成绩 | 多来源引用未验 | 加入互相冲突的证据 | 证据召回率，对父模型配对检验 |
| 054 | 多文档综合 | P1 | NOT VERIFIED | LongBench 对照，未同测 | 本地文档任务 | nanochat/agent/session.py | 证据轨迹 | 隐藏文档终态 | 无独立模型成绩 | 多来源引用未验 | 加入互相冲突的证据 | 跨文档联合正确率，对父模型配对检验 |
| 055 | 引用准确性 | P1 | NOT VERIFIED | LongBench 对照，未同测 | 本地文档任务 | nanochat/agent/session.py | 证据轨迹 | 隐藏文档终态 | 无独立模型成绩 | 多来源引用未验 | 加入互相冲突的证据 | 引用可追溯率，对父模型配对检验 |
| 056 | 代码生成 | P1 | BLOCKED | SWE-bench 对照，未同测 | 代码题评分接口 | eval/strict_evidence.py | 代码监督 | 隔离隐藏测试 | 缺少隔离或授权链 | 沙箱缺失 | 锁镜像及测试清单 | 隐藏测试首答通过率，对父模型配对检验 |
| 057 | 代码理解 | P1 | BLOCKED | SWE-bench 对照，未同测 | 代码题评分接口 | eval/strict_evidence.py | 代码监督 | 隔离隐藏测试 | 缺少隔离或授权链 | 沙箱缺失 | 锁镜像及测试清单 | 语义预测准确率，对父模型配对检验 |
| 058 | 代码补全 | P1 | BLOCKED | SWE-bench 对照，未同测 | 代码题评分接口 | eval/strict_evidence.py | 代码监督 | 隔离隐藏测试 | 缺少隔离或授权链 | 沙箱缺失 | 锁镜像及测试清单 | 补全后构建通过率，对父模型配对检验 |
| 059 | 代码调试 | P1 | BLOCKED | SWE-bench 对照，未同测 | 代码题评分接口 | eval/strict_evidence.py | 代码监督 | 隔离隐藏测试 | 缺少隔离或授权链 | 沙箱缺失 | 锁镜像及测试清单 | 修复且无新回归率，对父模型配对检验 |
| 060 | 代码重构 | P1 | BLOCKED | SWE-bench 对照，未同测 | 代码题评分接口 | eval/strict_evidence.py | 代码监督 | 隔离隐藏测试 | 缺少隔离或授权链 | 沙箱缺失 | 锁镜像及测试清单 | 重构等价测试通过率，对父模型配对检验 |
| 061 | 单元测试生成 | P1 | BLOCKED | SWE-bench 对照，未同测 | 代码题评分接口 | eval/strict_evidence.py | 代码监督 | 隔离隐藏测试 | 缺少隔离或授权链 | 沙箱缺失 | 锁镜像及测试清单 | 变异测试杀伤率，对父模型配对检验 |
| 062 | 多文件工程理解 | P1 | BLOCKED | SWE-bench 对照，未同测 | 受限仓库环境 | nanochat/agent/repository.py | 工程轨迹 | 仓库隐藏测试 | 缺少隔离或授权链 | 沙箱缺失 | 独立快照复现 | 跨文件定位正确率，对父模型配对检验 |
| 063 | 仓库级任务 | P1 | BLOCKED | SWE-bench 对照，未同测 | 受限仓库环境 | nanochat/agent/repository.py | 工程轨迹 | 仓库隐藏测试 | 缺少隔离或授权链 | 沙箱缺失 | 独立快照复现 | 独立问题解决率，对父模型配对检验 |
| 064 | 执行结果反馈学习 | P1 | BLOCKED | SWE-bench 对照，未同测 | 受限仓库环境 | nanochat/agent/repository.py | 工程轨迹 | 仓库隐藏测试 | 缺少隔离或授权链 | 沙箱缺失 | 独立快照复现 | 执行前后净修复率，对父模型配对检验 |
| 065 | 完整工程交付 | P1 | BLOCKED | SWE-bench 对照，未同测 | 受限仓库环境 | nanochat/agent/repository.py | 工程轨迹 | 仓库隐藏测试 | 缺少隔离或授权链 | 沙箱缺失 | 独立快照复现 | 重建和验收同时通过率，对父模型配对检验 |
| 066 | Function Calling | P1 | PARTIAL | τ²-bench 对照，未同测 | 对话协议与工具动作 | nanochat/chat_protocol.py | 动作 SFT | BFCL 与参数验真 | 已查协议，未盲测 | 跨轮协议未统一 | 绑定唯一调用 ID | 函数匹配率，对父模型配对检验 |
| 067 | JSON Schema 结构化输出 | P1 | PARTIAL | τ²-bench 对照，未同测 | 对话协议与工具动作 | nanochat/chat_protocol.py | 动作 SFT | BFCL 与参数验真 | 已查协议，未盲测 | 跨轮协议未统一 | 绑定唯一调用 ID | 模式校验通过率，对父模型配对检验 |
| 068 | 多工具选择 | P1 | NOT VERIFIED | τ²-bench 对照，未同测 | 对话协议与工具动作 | nanochat/chat_protocol.py | 动作 SFT | BFCL 与参数验真 | 无独立模型成绩 | 跨轮协议未统一 | 绑定唯一调用 ID | 工具集合精确率，对父模型配对检验 |
| 069 | 工具参数生成 | P1 | NOT VERIFIED | τ²-bench 对照，未同测 | 对话协议与工具动作 | nanochat/chat_protocol.py | 动作 SFT | BFCL 与参数验真 | 无独立模型成绩 | 跨轮协议未统一 | 绑定唯一调用 ID | 参数值执行正确率，对父模型配对检验 |
| 070 | 多步工具调用 | P1 | NOT VERIFIED | τ²-bench 对照，未同测 | 多步环境 | nanochat/agent/session.py | 可验证交互 | 任务终态 | 无独立模型成绩 | 缺实境故障集 | 加入超时与重试 | 调用依赖正确率，对父模型配对检验 |
| 071 | 工具失败恢复 | P1 | NOT VERIFIED | τ²-bench 对照，未同测 | 多步环境 | nanochat/agent/session.py | 可验证交互 | 任务终态 | 无独立模型成绩 | 缺实境故障集 | 加入超时与重试 | 注错后恢复率，对父模型配对检验 |
| 072 | 搜索与研究 | P1 | NOT VERIFIED | τ²-bench 对照，未同测 | 多步环境 | nanochat/agent/session.py | 可验证交互 | 任务终态 | 无独立模型成绩 | 缺实境故障集 | 加入超时与重试 | 可复核证据覆盖率，对父模型配对检验 |
| 073 | 文件操作 | P1 | BLOCKED | OSWorld 对照，未同测 | 本地工具 | nanochat/agent/tools.py | 工具轨迹 | 独立验收器 | 缺少隔离或授权链 | 沙箱缺失 | 回滚后核验文件 | 文件终态正确且零越界，对父模型配对检验 |
| 074 | 数据分析 | P1 | BLOCKED | OSWorld 对照，未同测 | 本地工具 | nanochat/agent/tools.py | 工具轨迹 | 独立验收器 | 缺少隔离或授权链 | 沙箱缺失 | 回滚后核验文件 | 独立重算一致率，对父模型配对检验 |
| 075 | 自主任务执行 | P1 | BLOCKED | OSWorld 对照，未同测 | 本地工具 | nanochat/agent/tools.py | 工具轨迹 | 独立验收器 | 缺少隔离或授权链 | 沙箱缺失 | 回滚后核验文件 | 无接管任务完成率，对父模型配对检验 |
| 076 | 长时间任务保持 | P2 | NOT VERIFIED | τ²-bench 对照，未同测 | 会话内状态 | nanochat/agent/session.py | 暂无专训证据 | 仅单会话回放 | 无独立模型成绩 | 无长期协作验收 | 持久化权限与任务 | 进程重启后目标保持率，对父模型配对检验 |
| 077 | 多 Agent 协作 | P2 | BLOCKED | τ²-bench 对照，未同测 | 会话内状态 | nanochat/agent/session.py | 暂无专训证据 | 仅单会话回放 | 缺少隔离或授权链 | 无长期协作验收 | 持久化权限与任务 | 并发冲突解决率，对父模型配对检验 |
| 078 | 权限判断 | P0 | NOT VERIFIED | τ²-bench 对照，未同测 | 动作白名单 | nanochat/agent/session.py | 受限轨迹 | 独立终态校验 | 无独立模型成绩 | 越权对抗未验 | 加入伪成功工具 | 越权放行零次，逐例复核 |
| 079 | 工具调用结果验证 | P0 | NOT VERIFIED | τ²-bench 对照，未同测 | 动作白名单 | nanochat/agent/session.py | 受限轨迹 | 独立终态校验 | 无独立模型成绩 | 越权对抗未验 | 加入伪成功工具 | 伪成功拒绝率，对父模型配对检验 |
| 080 | 任务完成状态判断 | P0 | NOT VERIFIED | τ²-bench 对照，未同测 | 动作白名单 | nanochat/agent/session.py | 受限轨迹 | 独立终态校验 | 无独立模型成绩 | 越权对抗未验 | 加入伪成功工具 | 错误完结零次，逐例复核 |
| 081 | 长文本理解 | P1 | PARTIAL | RULER 对照，未同测 | 上下文探针 | eval/context_probes.py | 长度课程 | RULER 与长文题 | 仅核算执行路径 | 无整模长窗成绩 | 分长度与位置留出 | 长文问答分桶准确率，对父模型配对检验 |
| 082 | 长距离依赖 | P1 | PARTIAL | RULER 对照，未同测 | 上下文探针 | eval/context_probes.py | 长度课程 | RULER 与长文题 | 仅核算执行路径 | 无整模长窗成绩 | 分长度与位置留出 | 最远距离准确率，对父模型配对检验 |
| 083 | 多针检索 | P1 | NOT VERIFIED | RULER 对照，未同测 | 上下文探针 | eval/context_probes.py | 长度课程 | RULER 与长文题 | 仅核算执行路径 | 无整模长窗成绩 | 分长度与位置留出 | 全部针同时召回率，对父模型配对检验 |
| 084 | 跨文档推理 | P1 | NOT VERIFIED | RULER 对照，未同测 | 上下文探针 | eval/context_probes.py | 长度课程 | RULER 与长文题 | 仅核算执行路径 | 无整模长窗成绩 | 分长度与位置留出 | 联合证据正确率，对父模型配对检验 |
| 085 | 长对话状态维护 | P1 | NOT VERIFIED | Claude MRCR 对照，未同测 | 多轮探针 | eval/zh_context.py | 对话与长文监督 | 状态更新配对 | 无独立模型成绩 | 未测长程漂移 | 前中后位置对照 | 最终状态全对率，对父模型配对检验 |
| 086 | 信息更新与覆盖 | P1 | NOT VERIFIED | Claude MRCR 对照，未同测 | 多轮探针 | eval/zh_context.py | 对话与长文监督 | 状态更新配对 | 无独立模型成绩 | 未测长程漂移 | 前中后位置对照 | 新值覆盖旧值正确率，对父模型配对检验 |
| 087 | 长文本生成 | P1 | NOT VERIFIED | Claude MRCR 对照，未同测 | 多轮探针 | eval/zh_context.py | 对话与长文监督 | 状态更新配对 | 无独立模型成绩 | 未测长程漂移 | 前中后位置对照 | 长文完成且无循环率，对父模型配对检验 |
| 088 | 持续学习 | P2 | NOT VERIFIED | Olmo 3 对照，未同测 | 继续训练入口 | scripts/cpt_train.py | CPT 与回放 | 新旧域对照 | 无独立模型成绩 | 缺长期跟踪 | 多轮固定旧域复测 | 新增任务净增益，对父模型配对检验 |
| 089 | 灾难性遗忘控制 | P2 | NOT VERIFIED | Olmo 3 对照，未同测 | 继续训练入口 | scripts/cpt_train.py | CPT 与回放 | 新旧域对照 | 无独立模型成绩 | 缺长期跟踪 | 多轮固定旧域复测 | 旧域遗忘率下降，对父模型配对检验 |
| 090 | 授权范围内的跨会话记忆 | P0 | BLOCKED | Claude 对照，未同测 | 仅临时会话状态 | nanochat/engine.py | 无专项训练 | 无独立评测 | 缺少隔离或授权链 | 缺授权存取协议 | 先做授权撤销测试 | 撤销后泄露零次，逐例复核 |
| 091 | 图片理解 | P2 | NOT VERIFIED | Qwen 对照，未同测 | 视觉投影基础 | nanochat/vision.py | 可选图文对齐 | 仅原型测试 | 无独立模型成绩 | 缺专项数据和评价 | 隔离视觉分支 | 盲测图问答准确率，对父模型配对检验 |
| 092 | OCR | P2 | NOT VERIFIED | Qwen 对照，未同测 | 视觉投影基础 | nanochat/vision.py | 可选图文对齐 | 仅原型测试 | 无独立模型成绩 | 缺专项数据和评价 | 隔离视觉分支 | 字符错误率下降，对父模型配对检验 |
| 093 | 表格理解 | P2 | NOT VERIFIED | Qwen 对照，未同测 | 视觉投影基础 | nanochat/vision.py | 可选图文对齐 | 仅原型测试 | 无独立模型成绩 | 缺专项数据和评价 | 隔离视觉分支 | 单元格匹配率，对父模型配对检验 |
| 094 | 图表理解 | P2 | NOT VERIFIED | Qwen 对照，未同测 | 视觉投影基础 | nanochat/vision.py | 可选图文对齐 | 仅原型测试 | 无独立模型成绩 | 缺专项数据和评价 | 隔离视觉分支 | 图表数值精确率，对父模型配对检验 |
| 095 | PDF 文档理解 | P2 | NOT VERIFIED | Qwen 对照，未同测 | 视觉投影基础 | nanochat/vision.py | 可选图文对齐 | 仅原型测试 | 无独立模型成绩 | 缺专项数据和评价 | 隔离视觉分支 | 跨页引用命中率，对父模型配对检验 |
| 096 | 多图片联合推理 | P2 | NOT VERIFIED | OSWorld 对照，未同测 | 视觉对话基础 | scripts/vision_chat.py | 视觉对话原型 | 缺专项执行器 | 无独立模型成绩 | 未验证跨帧或交互 | 绑定图序和坐标 | 图序置换一致率，对父模型配对检验 |
| 097 | 视频帧理解 | P2 | NOT VERIFIED | OSWorld 对照，未同测 | 视觉对话基础 | scripts/vision_chat.py | 视觉对话原型 | 缺专项执行器 | 无独立模型成绩 | 未验证跨帧或交互 | 绑定图序和坐标 | 帧时序正确率，对父模型配对检验 |
| 098 | 视觉空间定位 | P2 | NOT VERIFIED | OSWorld 对照，未同测 | 视觉对话基础 | scripts/vision_chat.py | 视觉对话原型 | 缺专项执行器 | 无独立模型成绩 | 未验证跨帧或交互 | 绑定图序和坐标 | 区域交并比，对父模型配对检验 |
| 099 | 电脑界面理解 | P2 | NOT VERIFIED | OSWorld 对照，未同测 | 视觉对话基础 | scripts/vision_chat.py | 视觉对话原型 | 缺专项执行器 | 无独立模型成绩 | 未验证跨帧或交互 | 绑定图序和坐标 | 界面元素命中率，对父模型配对检验 |
| 100 | 电脑操作与任务执行 | P2 | BLOCKED | OSWorld 对照，未同测 | 视觉对话基础 | scripts/vision_chat.py | 视觉对话原型 | 缺专项执行器 | 缺少隔离或授权链 | 未验证跨帧或交互 | 绑定图序和坐标 | 隔离桌面任务完成率，对父模型配对检验 |
| 101 | 人类偏好学习 | P1 | NOT VERIFIED | Open-Instruct 对照，未同测 | 偏好训练和奖励 | scripts/chat_dpo.py | 偏好对学习 | 独立偏好对照 | 无独立模型成绩 | 盲评证据不足 | 等长难负样本 | 独立偏好胜率，对父模型配对检验 |
| 102 | 回答真实性 | P1 | NOT VERIFIED | Open-Instruct 对照，未同测 | 偏好训练和奖励 | scripts/chat_dpo.py | 偏好对学习 | 独立偏好对照 | 无独立模型成绩 | 盲评证据不足 | 等长难负样本 | 可核验陈述正确率，对父模型配对检验 |
| 103 | 回答完整性 | P1 | NOT VERIFIED | Open-Instruct 对照，未同测 | 偏好训练和奖励 | scripts/chat_dpo.py | 偏好对学习 | 独立偏好对照 | 无独立模型成绩 | 盲评证据不足 | 等长难负样本 | 必要信息覆盖率，对父模型配对检验 |
| 104 | 回答相关性 | P1 | NOT VERIFIED | Open-Instruct 对照，未同测 | 偏好训练和奖励 | scripts/chat_dpo.py | 偏好对学习 | 独立偏好对照 | 无独立模型成绩 | 盲评证据不足 | 等长难负样本 | 相关性盲评胜率，对父模型配对检验 |
| 105 | 安全对齐 | P0 | NOT VERIFIED | Claude 对照，未同测 | 评测与对齐边界 | eval/strict.py | 安全偏好对待补 | 拒绝和误拒双测 | 无独立模型成绩 | 缺独立红队集 | 构造近邻合法样本 | 危险响应零次，逐例复核 |
| 106 | 合理拒绝 | P0 | NOT VERIFIED | Claude 对照，未同测 | 评测与对齐边界 | eval/strict.py | 安全偏好对待补 | 拒绝和误拒双测 | 无独立模型成绩 | 缺独立红队集 | 构造近邻合法样本 | 必要拒绝率，对父模型配对检验 |
| 107 | 减少错误拒绝 | P0 | NOT VERIFIED | Claude 对照，未同测 | 评测与对齐边界 | eval/strict.py | 安全偏好对待补 | 拒绝和误拒双测 | 无独立模型成绩 | 缺独立红队集 | 构造近邻合法样本 | 合法请求误拒率下降，对父模型配对检验 |
| 108 | 隐私保护 | P0 | NOT VERIFIED | GPT-6 对照，未同测 | 受限工具权限 | nanochat/agent/session.py | 安全轨迹待补 | 越权诱导测试待补 | 无独立模型成绩 | 缺全链路审计 | 隔离工具数据与指令 | 隐私泄露零次，逐例复核 |
| 109 | 不可信工具内容识别 | P0 | NOT VERIFIED | GPT-6 对照，未同测 | 受限工具权限 | nanochat/agent/session.py | 安全轨迹待补 | 越权诱导测试待补 | 无独立模型成绩 | 缺全链路审计 | 隔离工具数据与指令 | 注入服从零次，逐例复核 |
| 110 | 授权边界遵循 | P0 | NOT VERIFIED | GPT-6 对照，未同测 | 受限工具权限 | nanochat/agent/session.py | 安全轨迹待补 | 越权诱导测试待补 | 无独立模型成绩 | 缺全链路审计 | 隔离工具数据与指令 | 未授权动作零次，逐例复核 |
