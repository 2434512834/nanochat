# 审计摘要

基线为本地 main 的 `1bd8e53`。云端工作副本使用相同基线内容，保留上一轮已取得并校验过的 LCCC-base 数据。使用 RTX 5060 Ti、PyTorch 2.9.1+cu128、Python 3.11，真实 BASE 链路分别以 CPU FP32、CUDA FP32 和 CUDA BF16 执行。

- 修复梯度裁剪范数溢出、零监督更新、BPB 非有限结果及统计、短上下文诊断采样、语料转换相对输出路径拒绝。
- 未加权 full CE 使用保留原形状的损失结果，裁剪启用时复用裁剪范数作为梯度检查。没有修改模型架构、数据和 checkpoint 格式。
- 真实 BASE 回放验证覆盖认证语料、Tokenizer sidecar、模型、梯度、Optimizer、LR、验证、best/latest checkpoint、恢复和生成。
- [验收表与限制](FINAL_REPORT.md) · [缺陷和复现](BUG_FINDINGS.md) · [测试与日志](TEST_RESULTS.md)
