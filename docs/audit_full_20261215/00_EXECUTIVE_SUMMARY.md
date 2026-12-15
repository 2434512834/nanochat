# nanochat 全链路审计结论

**CONDITIONAL_PASS**。确认 **4 个 BUG，已修复 4 个，已确认未修复 0 个**。其中 P1 1 个、P2 3 个，P0、P3 各 0 个。

| 编号 | 确认的问题 |
| --- | --- |
| BUG-001 | 极端学习率导致优化器在失败前已经更新其他参数组。 |
| BUG-002 | 非连续张量让 Base BPB 评测异常退出。 |
| BUG-003 | 极高温采样对极端有限 logits 算错概率。 |
| BUG-004 | 单卡 CUDA 的参数、梯度和优化器显存分项误报为零。 |

云服务器最终回归 **1,045 通过、0 失败、37 跳过**。真实 LCCC 的 Base 和 SFT 分别完成连续 4 步和在第 2 步恢复的对照，权重与优化器逐位一致，逐步 loss、LR、数据和 RNG 状态一致。真实 SFT 检查点通过推理与 KV Cache 对照。仓库的 `runs/acceptance.sh --gpu` 也通过了 13,000 词表的独立技术验收。4 步模型的中文开发集 gold-history 和 self-history 都是 **0/15**。

已具备在验证过的单卡配置下开展限步 Base、SFT 和精确续训的技术条件。正式质量、长程稳定性、多卡和真实 GSM8K RL 仍需各自的证据。没有新增确认的重复计算缺陷。显存误报已修复，生产容量与稳态性能仍需单独测量。

基线分支 `main`，Git SHA `b7ceb4792cbb065b1d8690565f175d7ac3ee65b4`，起始工作区干净。云端用独立源码副本，未提交或推送代码，用户的原始数据和已有检查点未覆盖。

- [缺陷清单](03_BUG_FINDINGS.md) · [复现对照](04_BUG_REPRODUCTION.md) · [修改清单](05_FIX_LOG.md)
- [回归结果](06_TEST_RESULTS.md) · [实际验收](17_ACCEPTANCE_REPORT.md) · [性能](15_PERFORMANCE_AUDIT.md)
- [残余风险与下一步](16_RESIDUAL_RISKS.md) · [机器可读指标](metrics.json)
