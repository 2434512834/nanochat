# 训练生命周期

1. 先固定输入 Checkpoint、Tokenizer、数据来源与切分，再根据阶段选择 MID、SFT 或 DPO。新数据与新训练配比使用新训练标签。断点恢复使用相同数据和训练计划。
2. 为新模型保留独立的训练验证集、最终测试集，以及校准拟合集。冻结测试样本指纹、评测策略、预算和阈值后运行父模型与候选模型。
3. 继续预训练使用[语料配比及独立 BPB](continued_pretraining.md)。能力训练可接入[工具与推理](capability_sft.md)、[蒸馏](distillation_self_training.md)和[安全对齐](safety_calibration.md)。
4. 对增量模型运行[回放与回归门禁](continual_learning.md)。保留父模型、候选权重、评测报告及决策记录，便于复现与回滚。
