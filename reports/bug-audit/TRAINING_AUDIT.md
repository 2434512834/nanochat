# 训练审计

- CUDA 现场在 13,000 词 RustBPE、同一 LCCC-base 数据、小模型 BF16 上分别走同步与异步 BASE 真实 CLI。每种模式都比较连续 3 步与 1+2 步恢复，参数和 optimizer state 逐位相同，最终训练内验证 BPB 均为 3.681926。
- 复测 BASE/RL/SFT 合成夹具、Optimizer 和 LR、checkpoint 指纹、游标、写入失败和恢复，以及上轮已修复的 loss 路径。
- 本轮的固定答案探针从真实 LCCC-base 选少量短对话，Assistant mask 用于构造 next-token 目标，评估使用自由生成而非 teacher forcing。
- 尚未验证真正的多卡 NCCL 长程恢复、长时间训练的数值/能力漂移，以及生产级全阶段训练。

同步和异步模式横向比较时，模型权重、AdamW 状态及验证 BPB 一致。游标记录中的目录和 Parquet 绝对路径对应各自工作目录，其余字段一致。

真实 LCCC-base 的四条训练问答在 100 步 BF16 Assistant 监督过拟合后，loss 9.445138 → 0.000688，贪心自由生成精确匹配 0/4 → 4/4。独立验证四条的 loss 9.477923 → 4.592178，精确匹配仍为 0/4。该实验验证了拟合与解码链路，未验证泛化。
