# 训练目标和监督一致性

PASS（实现）。Base 的真实 CLI 用 LCCC-base train/val 128/64、GQA BF16，连续 3 步与 1+2 续训逐位一致。以显式 y=x[1:] 的 CUDA 三层探针辅助检查切片下的学习行为。保留文档边界、BOS 和尾标的语义由 packing 套件覆盖。

SFT 从 Base step 3 继承，用独立审核的 LCCC 首两条消息构造 32/16 个 prompt/completion。两步真实 CLI 记录 loss 9.474264、9.456355，验证 BPB 5.7450 → 5.7345。独立能力题还未答对。标签视角用角色边界、assistant 前缀、IM_END、尾随换行检查实际序列。跨任务梯度干扰、固定答案权重与规模回归需后续测试。日志 round5-base.log、round5-sft.log、round5-behavior.log。
