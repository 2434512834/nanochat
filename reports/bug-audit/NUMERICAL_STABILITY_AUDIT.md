# 数值稳定性

审计梯度、token mask、加权分母及 BF16 推理。复用独立 FP64 attention gradcheck、手算 weighted CE、FP32 与 BF16 梯度对照、真实 CUDA Liger 对原生梯度对照。含忽略位上的非有限值，以及有效位置非有限值异常路径。

真实 GQA Base BF16 连续 3 步与 1+2 恢复的权重、优化器状态逐位相等。真实 GQA SFT BF16 的两次训练 loss 为 9.474264 和 9.456355，验证 BPB 为 5.7450 → 5.7345。小样本仅用于检查执行和数值趋势。详见 [分布式和恢复](DISTRIBUTED_TRAINING_AUDIT.md) 与 [测试](TEST_QUALITY_AUDIT.md)。

设备仅 RTX 5060 Ti。专用 FA2/FA3 与其他 GPU 的稳定性缺少实测。
