# Phase 4 单卡审计

实施基线为 `15d6e4b`，本地 `main` 为 `a09a2ce`。多模态、多 GPU 和 Agent 暂不纳入。

| 模块 | 状态 | 证据及边界 |
| --- | --- | --- |
| 规模实验工具 | PASS | [规模运行时](../../nanochat/runtime/scaling_plan.py)已有固定 Token、固定 FLOPs、多种子、Profile 收集和拟合。[CLI](../../scripts/base/scaling_plan.py)已有规划、启动脚本、收集及汇总，本批补充独立计划校验。 |
| 规模定律和显存扩展结论 | BLOCKED | [显存估算](../../nanochat/memory_report.py)可复用。LCCC 小切片缺正式规模矩阵要求的冻结数据目录清单。本批不拟合联合 Loss(N,D) 或推导计算最优预算。 |
| 单卡启动 | PASS | [规模启动器](../../launchers/speedrun.sh)的 scaling_laws 模式默认 1 个进程，仍支持显式覆盖。speedrun 和 miniseries 保留原默认值。 |
| INT8 与 HTTP | 有实现 | [INT8 加载器](../../quantization/deployment.py)已核验文件、Tokenizer 和模型结构。本批在[同一 HTTP 入口](../../chat/serve_http.py)增加 `--model-package`，源 checkpoint 和实际 INT8 包摘要分别记录。仍只量化 Transformer 投影。 |
| INT4 / GGUF / ONNX | NOT_IMPLEMENTED | 没有新增未验收的量化内核或转换器。 |
| 生产部署 | NOT_TESTED | 既有原生包、HTTP、SSE 和连续批处理保留。自动切流、生产监控、容器和发布运维仍需独立验收。 |
