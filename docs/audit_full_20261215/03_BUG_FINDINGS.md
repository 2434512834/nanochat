# 确认的缺陷

| 编号 | 优先级 | 位置 | 触发与影响 | 修复 |
| --- | --- | --- | --- | --- |
| BUG-001 | P1 | [MuonAdamW.step](../../nanochat/optim.py#L675)、[_validate_step_inputs](../../nanochat/optim.py#L317) | 后置 AdamW 组学习率为有限 Python 值 `1e100`，写入 FP32 标量时溢出。前置组已更新，两个组的步数都已递增。污染失败进程的内存训练状态。 | 每次更新前检查所有组实际 LR、衰减和乘积。Muon 采用矩阵缩放后的 LR 与执行 dtype。用既有 rank 同步传播失败。 |
| BUG-002 | P2 | [evaluate_bpb](../../nanochat/loss_eval.py#L117) | 合法的非连续目标张量或逐 Token loss 会被 `view(-1)` 拒绝，BPB 无法计算。 | 用 `reshape(-1)` 保留相同逻辑元素顺序和归一化。 |
| BUG-003 | P2 | [sample_next_token](../../nanochat/engine.py#L141) | FP32 logits `[3e38, -3e38, -inf]`、温度 `3e38` 时，中心化先溢出成负无穷，误将约 11.92% 的概率清零。 | 可能产生实质误差的极高温区间先转 FP64 再中心化。一般温度路径保持原有 FP32 运算。 |
| BUG-004 | P2 | [training_memory_components](../../nanochat/hardware_metrics.py#L52) | 单卡入口传 `cuda`，张量实际在 `cuda:0`。直接比较设备对象使参数、梯度和优化器分项全为零。 | 统计前解析进程当前 CUDA 设备。 |

确认 4 项，P0 0 项，P1 1 项，P2 3 项，P3 0 项。对应机器可读记录在 [findings.jsonl](findings.jsonl)。未实测范围见 [16_RESIDUAL_RISKS.md](16_RESIDUAL_RISKS.md)。
