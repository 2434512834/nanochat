# Base 预训练审计

Base 的 BOS best-fit loader 生成相邻位移的输入和目标。独立文档模式屏蔽跨文档目标、注意力和 Smear。重置 RoPE 使用 document ID。模型检查 GQA 头数整除、运行时张量形状和 attention backend。测试覆盖 MHA、GQA、小模型层数、Dense/Sparse 梯度及改变前篇文档后后篇 logits 的隔离性。

训练按有效 target 数对累积窗口归一化，评测用字节数归一化。Base 评测检查到 BUG-002，优化器更新检查到 BUG-001。LR 曲线、实际组 LR、独立验证和 held-out test 的记录见 [17_ACCEPTANCE_REPORT.md](17_ACCEPTANCE_REPORT.md)。

Base 用真实 LCCC 的小模型验收范围和长程训练边界见 [16_RESIDUAL_RISKS.md](16_RESIDUAL_RISKS.md)。
