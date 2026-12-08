# Phase 3 单卡文本审计

本地实施基线为 `15d6e4b`，本地 `main` 为 `a09a2ce`。变更限于 HTTP 请求和结构化文本响应。多模态、多 GPU、Agent 暂不纳入。

| 模块 | 状态 | 现有实现与本批边界 |
| --- | --- | --- |
| 原生推理 | DONE | [HTTP](../../chat/serve_http.py) 已实现 OpenAI 兼容文本路径与流式响应，原生包已有 [Prefill/Decode 探针](../../chat/deployment_probe.py)。沿用部署入口和缓存引擎。 |
| 结构化输出 | PARTIAL | [结构化响应](../../chat/structured_output.py)支持缓冲后验证 `json_object` 和 JSON Schema 子集。逐 token 约束解码及结构化流式输出尚未实现。 |
| INT8 | PARTIAL | [导出和加载](../../quantization/deployment.py)已存在。真实 SFT 模型的 INT8 HTTP、连续批处理和能力对照仍需验收。 |
| DPO / RM / PRM | PARTIAL | [DPO](../../scripts/preference/chat_dpo.py)、[RM](../../scripts/preference/chat_rm.py)、[PRM](../../scripts/prm/chat_prm.py)已有训练入口。LCCC 小样本没有本轮验收所需的独立偏好、奖励和过程标签。 |
| RLVR | PARTIAL | [RL 入口](../../scripts/rl/chat_rl.py)实际使用 `rlvr_reinforce_v1`，保留 dense process reward 的验证器验收。标准 PPO 训练路径仍为 MISSING。 |
| 蒸馏 | PARTIAL | [验证蒸馏](../../scripts/data/distill_verified.py)已有多候选筛选路径。本轮缺少已固定的教师和独立验收样本，Logits KD 和 Hidden-State KD 未实施。 |
| 安全 | PARTIAL | 已有[数据扫描](../../nanochat/data_quality/data_safety.py)、[行为评测](../../scripts/evaluation/behavior_eval.py)和[逐题配对](../../scripts/evaluation/paired_behavior.py)。新增的 HTTP JSON 输入完整性和输出校验是协议防护，运行时内容政策和独立对抗验收仍待完成。 |

## API 行为

- 在 `POST /v1/chat/completions` 传入 `{"response_format":{"type":"json_object"}}` 可要求输出是单个 JSON 对象。
- `json_schema` 需要 `name` 与 `schema`。根类型为 object，可使用 `properties`、`required`、布尔 `additionalProperties`、数组 `items` 和标量 `enum`。未支持的关键字在推理前返回 HTTP 400。
- 结构化请求使用 `stream=false`。模型仍按原有采样路径生成，全部候选通过校验后才发送 HTTP 200。如果任一候选无法通过严格 JSON 和 schema 校验，返回 HTTP 422，响应省略模型原文。
- 发现重复键、非有限数、非法 UTF-8 或无法在上下文内完整保留结构化提示时拒绝请求。普通文本生成继续走原有入口。
