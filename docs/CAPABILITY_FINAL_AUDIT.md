# 中文对话能力阶段验收

3090 云机离线回归 451 项通过，1 项跳过，6 项未选中，102 个子测试通过。精确复制的程序路径通过回归。隔离 SFT Checkpoint 的单条精确复制冒烟得分为 0/1，模型能力仍待验证。

| 能力 | 状态 | 证据与限制 |
| --- | --- | --- |
| CAP-01 文字操作 | PARTIAL | `nanochat/protocol/text_operations.py` 支持原样跨度与字面替换。严格复制、字节、跨度和诗文验证由 `tests/evaluation/test_capability_exact_text.py` 覆盖。自然语言参数提取及更广操作集待验收。 |
| CAP-02 阅读理解 | PARTIAL | `tasks/chat_eval.py` 有文本任务入口。正式留出集质量未验收。 |
| CAP-03 对话 | PARTIAL | `chat/chat.py` 有模型生成入口和历史预算处理。真实中文对话质量未验收。 |
| CAP-04 知识问答 | PARTIAL | 已有评测入口，联网或本地知识引用链路未验收。 |
| CAP-05 写作 | PARTIAL | 可通过对话生成。缺独立质量基准。 |
| CAP-06 古诗词 | PARTIAL | `tasks/verifiers.py` 提供诗文原样比对。未构建古诗词检索与正式留出集。 |
| CAP-07 记忆 | NOT_IMPLEMENTED | 未验证独立用户级持久记忆、检索和删除。 |
| CAP-08 数学与推理 | PARTIAL | 已有计算器和推理评测。正式能力得分未验证。 |
| CAP-09 语言与翻译 | PARTIAL | 通用对话入口可生成翻译。缺专项训练集及质量验收。 |
| CAP-10 情感与意图 | NOT_IMPLEMENTED | 未验证独立分类与路由契约。 |
| CAP-11 分类与信息标注 | PARTIAL | 现有声明式验证器可评估答案。缺正式能力数据。 |
| CAP-12 结构化输出 | PARTIAL | `tasks/verifiers.py` 有 JSON 对象验证器。缺正式能力得分及通用约束生成验收。 |
| CAP-13 工具运行时 | PARTIAL | `chat/tool_runtime.py` 和 ChatML 已通过此前本地工具与 SFT 冒烟。HTTP 工具兼容性未验收。 |
| CAP-14 天气 | NOT_IMPLEMENTED | 未接具体天气服务。 |
| CAP-15 网页搜索和阅读 | NOT_IMPLEMENTED | 未接具体搜索、抓取与引用适配器。 |
| CAP-16 基础工具 | PARTIAL | 计算器、换算和时间有实现，其他工具待验收。 |
| CAP-17 规划执行 | PARTIAL | 具备有限轮次工具循环，未验证通用计划器。 |
| CAP-18 代码 | BLOCKED | HumanEval、MBPP 缺隔离执行 runner。文本验证拒绝生成代码执行得分。 |

完整 ChatCORE 依赖全部正式 runner。P0 清单哈希通过只能确认输入快照完整。多模态尚未验收。
