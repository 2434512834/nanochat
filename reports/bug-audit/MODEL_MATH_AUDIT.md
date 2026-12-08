# 模型数学审计

本轮不修改 Transformer、Tokenizer 词表契约或 Loss 数学定义。复查并执行已有参考测试，包括 causal mask、GQA、RoPE、滑窗、SDPA、FP64 gradcheck、完整 logits 与 KV prefill/decode。按实际运行集成覆盖 FP32、BF16、Optimizer 和权重恢复。

加权 Liger 与原生 PyTorch 的 loss 与梯度、已屏蔽目标的 LM Head 非有限性及 AdamW 大 batch/微批累计由已提交的回归继续覆盖。外置 FA2/FA3、所有 TP/FSDP2 和不同硬件的算子组合未在本机单卡完全验收。
