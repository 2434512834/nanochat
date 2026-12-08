# 单卡纯文本实现矩阵

| 能力 | 状态 | 可核对的证据或缺口 |
| --- | --- | --- |
| SFT 静态混合及权重预检 | COMPLETE | [采样实现](../tasks/sft_mixture_config.py)及[回归测试](../tests/training/test_sft_mixture_weights.py)覆盖数值边界、有效 Token 配比和固定种子的样本顺序。 |
| BASE、SFT、恢复与原生部署 | PARTIAL | [生命周期验收](audits/lifecycle_deployment_gap_audit.md)覆盖单卡 LCCC 小样本训练、原生 BASE 恢复及服务。一套完整的长训和生产质量证据仍待积累。 |
| 数据治理、Tokenizer 与资源规划 | PARTIAL | 已有冻结数据目录、13K Tokenizer 契约和[显存估计](../nanochat/memory_report.py)。跨领域数据收益与不同目标硬件的全矩阵为 UNVERIFIED。 |
| 任务级 Loss、分区监督及动态课程 | PARTIAL | 现有 SFT 具备有效 Token 归一化和权重混合。任务级目标、分区指标及动态调度的恢复尚无本批证据。 |
| 规模定律与能力对照 | PARTIAL | [规模工具](../scripts/base/scaling_plan.py)和[配对评测](audits/dense_capability_upgrade.md)可用。完整规模矩阵和有统计支持的能力收益为 UNVERIFIED。 |
| DPO、RM、PRM、RLVR 和验证蒸馏 | PARTIAL | 现有训练和验证入口保留。[审计](../reports/phase3/PHASE3_AUDIT.md)区分了已实现的 REINFORCE、文本蒸馏和尚缺的独立 PPO、Logits KD 与 Hidden-State KD。 |
| INT8 和结构化 HTTP | PARTIAL | [量化部署](../reports/phase4/PHASE4_ACCEPTANCE.md)和[结构化响应](../reports/phase3/PHASE3_FINAL_ACCEPTANCE.md)已有单卡工程证据。模型质量与生产服务仍需验收。 |
