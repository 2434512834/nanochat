# Phase 3 HTTP 小样本验收

本次修改 [HTTP 请求路径](../../chat/serve_http.py)，新增 [结构化校验](../../chat/structured_output.py)及其[单元测试](../../tests/inference/test_structured_output.py)，并扩展了 [HTTP 系统测试](../../tests/system/test_http_streaming.py)。没有删除文件或修改训练数据、模型权重。

| 验收 | 结果 |
| --- | --- |
| 本地 schema 单元测试 | 3 项通过 |
| 云端单元与 HTTP 系统测试 | 7 项和 9 个子测试通过。固定输出的 CPU 测试分别覆盖结构化成功和拒绝，以及现有 SSE 和客户端断开 |
| CUDA 候选 | RTX 5060 Ti 上加载既有 LCCC 派生 SFT 第 2 步部署包。`/health` 核对模型和 tokenizer 身份通过 |
| CUDA HTTP 实测 | 普通生成返回 200；不支持的 Schema、结构化流式请求、重复键请求返回 400；模型生成的非法 JSON 返回 422；随后普通生成仍返回 200 |

初次回测中，64 Token 上下文无法完整容纳通用 JSON 提示。缩短 `json_object` 的固定提示后，真实模型请求进入生成，并触发预期的输出校验。上下文不足的请求仍被明确拒绝。

本批验收覆盖结构化 HTTP 协议和失败关闭。小模型未证明能稳定生成有效结构化结果。本轮未新增训练，也未验收 PPO、Logits KD、Hidden-State KD、完整内容安全或量化 HTTP。其余范围见[审计](PHASE3_AUDIT.md)。

云端日志保存在 `/hy-tmp/nanochat-phase3-http.AWh8HMyi/`，包括 `tests-final.log`、`probe-final.log` 和 `server-final.log`。候选服务回测后已停止。
