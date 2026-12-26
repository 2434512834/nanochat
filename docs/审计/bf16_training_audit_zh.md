# BF16 训练链审计

环境为 WSL Ubuntu、单卡 RTX 4060 Ti 16 GB、PyTorch 2.9.1+cu128。设备计算能力为 SM 8.9，PyTorch 确认支持 BF16。实跑采用 1 层、宽 64、上下文 64、词表 512 的小模型。BASE 使用仓库本地 Parquet 实际训练，SFT 使用本地 LCCC。RL 和 DPO 采用可控小样本，RL 由模型实际生成回答并验证奖励。

**结论：显式 BF16 的小模型链路已完成 BASE → SFT → 冷启动 → RLVR → DPO。当前正式配方在这台机器上无法按默认设置完成同样的链路。**

## 已确认的问题

1. **正式 DSA BASE 配置与默认 CUDA Graph 冲突。** 正式配方同时使用 DSA 和独立文档。4060 Ti profile 默认开启 Graph，生产入口在捕获前拒绝该组合。单独指定 `--cuda-graph=off` 又在投影编译开关校验处失败。重试组合为 `--cuda-graph=off --compile-projection=off --compile-rmsnorm=off`。[正式配方](../../runs/formal_cycle.json#L30) · [Graph 准入](../../nanochat/gpu_profiles/graph.py#L22) · [开关校验](../../nanochat/gpu_profiles/execution.py#L4)
2. **RLVR 默认 CUDA Graph 在反向传播时失败。** 从 BF16 SFT 冷启动 checkpoint 进行真实采样，获得奖励差异后进入反向，PyTorch 报告后续 Graph 执行覆盖了反向仍需读取的张量。普通 RLVR 和联合 RL 均复现。两条路径在 `--cuda-graph=off` 下分别完成更新。[Graph 包装](../../nanochat/gpu_profiles/stage_graph.py#L13) · [RL 反向](../../scripts/rlvr_train.py#L38)
3. **正式配方后半段省略 BF16，且没有 DPO。** 通用阶段入口的 `--compute-dtype` 默认值是 `float32`，加载上游 checkpoint 时允许改变精度。仅在 BASE 设 BF16 或仅设置 `NANOCHAT_DTYPE=bfloat16` 无法覆盖这个显式默认值。正式 JSON 没有 DPO 阶段，流程编排器和示例配方支持 RLVR 后接 DPO。[精度默认值](../../nanochat/training_routes/stage_options.py#L46) · [阶段模型加载](../../scripts/stage_train.py#L193) · [实际配方](../../runs/formal_cycle.json) · [DPO 示例](../../runs/training_cycle.example.json#L189)
4. **RL 更新取决于组内奖励差异。** 弱冷启动 checkpoint 的贪心验证虽得到 1.0，实际训练采样在组大小 64 和 512 均触发无奖励差异保护。更充分的冷启动产生了可用的训练信号。单独查看贪心验证准确率无法判断 RL 能否持续更新。[无信号保护](../../scripts/stage_train.py#L669)

## 实测

- BASE MHA/SDPA 完成 4 次 BF16 更新及一次 Graph replay。最终验证 BPB 4.880506。
- SFT 从 BASE step 4 恢复模型，完成 2 次 BF16 更新并发布 checkpoint。64 token 的验证只覆盖 1 条样本，日志标记覆盖不足。
- 冷启动从 SFT step 2 接续训练 32 步，BF16 验证损失从 6.24495 降至 0.35643。

- DSA BASE 关闭上述三个开关后完成 4 次 BF16 更新。最终验证 BPB 4.880504。
- Indexer 从 DSA BASE 接续完成 2 步，验证稀疏注意力质量（sparse mass）为 0.4750，低于 0.50 的正式配置门槛，按设计拒绝发布。单独以 0.45 门槛核验发布路径，正式配方的门槛仍为 0.50。
- 普通 RLVR 关闭 Graph 后完成 2 次更新，真实采样通过率分别为 51.56% 和 57.81%。联合 RL 关闭 Graph 后完成 1 个训练步，其中执行 2 轮策略更新，并记录了 22 个策略 token。
- DPO 从 RLVR step 2 载入策略和参考模型，Graph 开关两组各完成 2 次更新并发布 checkpoint。两组单条验证样本上的损失均从 0.693147 到 0.693474，偏好准确率从平局计分 0.5 到 0.0。该样本只用于核验训练和交接。两组最终权重的最大绝对差为 2.19e-5。
- WSL 回归测试 29 项通过，覆盖通用阶段、训练流程与正式配方解析，以及独立 `chat_rl` 的入口和 checkpoint 逻辑。独立 `chat_rl` 的回归使用 CPU 和模拟 rollout，本次真实 CUDA RL 实跑使用 `rlvr_train`。

生产 D32 的 131,072 次 BASE 更新、完整数据质量门禁、正式 agent 阶段、长上下文、分布式及 BF16 中断恢复不在本次小模型实跑覆盖范围内。此审计未修改训练实现或正式配方。

重新加载 checkpoint 后确认核心链路各阶段都有权重变动，权重全为有限值，compute dtype 均为 BF16，父 checkpoint ID 连续。原始日志与 checkpoint 复查记录见 [审计产物](../../outputs/bf16_training_audit/checkpoints.jsonl)。


