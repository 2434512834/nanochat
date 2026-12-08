# Phase 4 单卡验收

在 RTX 5060 Ti、PyTorch 2.9.1+cu128、TorchAO 0.15.0 上，以同一个 LCCC 派生 SFT 第 2 步 checkpoint 对照。13K tokenizer 与源 checkpoint 的摘要一致。没有新增训练或更改既有训练产物。

## 通过项

- INT8 导出后在新进程完成 Prefill、Decode 与 KV Cache 检查。
- 两种精度各完成 16 个相同生成请求，四个并发客户端，实际 Decode batch 最大为 3。SSE 均收到结束标记。INT8 服务使用空 `NANOCHAT_BASE_DIR`，健康检查与生成报告均验证实际部署包摘要。
- 云端通过 14 项测试和 9 个子测试。规模 launcher dry-run 输出 24 条 BASE 训练命令，无多进程启动命令。

## 小样本对照

| 指标 | BF16 | INT8 |
| --- | ---: | ---: |
| LCCC 验证 BPB，64 条、2,656 个目标 Token | 3.683724 | 3.683959 |
| 同一并发短请求的端到端 P50 | 81.84 ms | 108.40 ms |
| 同一并发短请求的端到端 P95 | 127.19 ms | 172.27 ms |
| 序列化权重文件 | 15,086,499 B | 7,132,766 B |

INT8 对 BF16 的 Top-1 一致率为 60.62%，相对 Logits L2 误差为 22.96%，16 个贪婪生成请求中 3 个文本完全相同。对照限制为最多 64 个 Token 的验证窗口和 4 个生成 Token 的 HTTP 请求。延迟只反映这次顺序执行的小样本观测，源 checkpoint 文件与 INT8 序列化文件也包含不同存储精度。对同一批被量化的投影参数，BF16 字节数为 851,968，INT8 含 scale 为 431,616。

部署链路通过。该模型在量化后出现明显输出差异，本批未通过生产质量或加速验收。尚未测试目标大模型、峰值显存和真实能力集。INT4 未实现。规模矩阵仍缺冻结数据目录清单。见[审计](PHASE4_AUDIT.md)。

云端证据位于 `/hy-tmp/nanochat-phase4-int8.GL24k8Hu/acceptance-summary.json`，含文件大小、质量指标及 HTTP 对照。测试服务已停止。
