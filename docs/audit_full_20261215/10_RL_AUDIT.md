# RL 审计

`scripts.chat_rl` 实现 GSM8K 的组内相对策略梯度。固定温度 1 和全词表采样使 rollout 与训练 log-probability 同口径。优势为组奖励减去组均值。当前 KL 用于衡量固定探针上更新前后分布偏移。代码没有独立参考策略的 KL 罚项，也没有 PPO clipping。

Rollout 包含模型采样的结束标记，屏蔽 prompt、工具结果和 padding。无有效目标或无混合奖励时跳过更新，连续无信号达到上限时失败。Checkpoint 存尝试数、成功更新数、rank 游标、采样身份及 RNG。既有入口 smoke 用确定性模型采样输入驱动真实训练、优化器和恢复，另有两 rank Gloo 断点测试。

LCCC 专用 SFT 没有 GSM8K 训练/开发分区证明，不能当正式 RL 来源。正式 RL 需要由 GSM8K/SFT 训练路径产出的匹配来源。实测项及奖励样例见 [metrics.json](metrics.json) 和 [06_TEST_RESULTS.md](06_TEST_RESULTS.md)。

同一标准答案的实测奖励为：唯一且正确的最后一行标记得 1，错误答案、部分答案、空答案、格式错误及重复标记得 0。前面有长过程文字且最后一行唯一正确，仍得 1。跨进程 smoke 覆盖零有效目标跳过、后续成功更新及 checkpoint 恢复，与连续运行结果一致。
