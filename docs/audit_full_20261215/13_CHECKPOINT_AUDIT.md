# Checkpoint 审计

当前 v2 格式先把模型/optimizer 分片写入暂存目录，再发布元数据，记录模型配置和 tokenizer 绑定，恢复时核对内容散列和 rank 对齐。浮点策略、FP16 scaler、RNG、Base 游标、SFT packer 和 RL 尝试/提交游标由各入口保存。

故障测试覆盖写入 ENOSPC 的注入、并发发布、文件损坏、缺失 rank、配置与词表不匹配、终点恢复与旧格式兼容。没有在共享云盘上人为耗尽实际磁盘。Base SIGTERM 和 SFT 提交后进程退出是单独做的训练入口对照。

真实小样本在相同步数目标下做连续 4 步与第 2 步保存后恢复 2 步的对照。保存点权重、优化器、RNG、游标、有效目标与逐步 loss/LR 的证据见 [17_ACCEPTANCE_REPORT.md](17_ACCEPTANCE_REPORT.md) 和 [metrics.json](metrics.json)。
