# 分布式训练和恢复

同一 LCCC-base GQA BF16 配置执行真实 Base CLI 连续 3 步和 1+2 步。两端权重、优化器组与优化器状态逐位一致，dataloader_state_by_rank、training_contract、val_bpb 完全相等。恢复 step 3 的训练记录 val BPB 为 3.6815319147911456，best 解析到 step 2。

套件包含 CPU Gloo 双 rank 的实际 BPB 分母归约和 RL 采样 logprob 流程，以及单 rank 的 FSDP2 DCP 参数物化。单 GPU 无法验收多 GPU NCCL、FSDP2 分片、跨 rank 中断与恢复顺序。
