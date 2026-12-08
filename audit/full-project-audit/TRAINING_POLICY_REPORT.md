# 训练生命周期

- BASE 以 optimizer step 为 LR 时钟。测试覆盖固定和可变 batch token、线性／余弦端点、参数组 LR 与恢复时的绝对 step。
- 真实 LCCC-base 的三步配置记录的 LR multiplier 为 1.00、1.00、0.05。CPU FP32、CUDA BF16 各自以连续 3 步与 1+2 步恢复比较。模型参数、优化器状态、参数组、训练契约和数据游标一致。
- 正式入口用实测验证 BPB 触发 early stopping。patience=1、min_delta=100 的夹具在第二次验证停止，保留 step 2，未写 step 3。
- 全零监督从先前成功推进 1 步和写 checkpoint，变为在 optimizer 前失败。检查在变长或加权分母路径启用，使用已归约的全局权重。
- 最大步数已执行。缩放 token 预算是整体 step 的近似目标，未将它验证为硬 Max Tokens 上限。正式生产 horizon、多卡 resume 以及所有阶段的中断点矩阵未验收。
