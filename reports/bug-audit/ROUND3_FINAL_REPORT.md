# 第三轮深层审计

基线为 main 7b4d1b3 加上前两轮审计工作树，云端目录 /hy-tmp/nanochat-branch-review/audit-round5。Linux RTX 5060 Ti 16 GiB、PyTorch 2.9.1+cu128、Python 3.11.12。实际训练和行为回测使用 LCCC-base 和 13,000 词表。合成能力题与 synthetic canary 隔离于真实训练数据。

| ID | 状态 | 实现错误及修复 |
| --- | --- | --- |
| SAMP-01 | FAIL → PASS | Top-K=1 遇到四个并列最大值时实际采到 4 个 ID，每个 logp 约 −1.3863。改用明确索引截断，候选数量严格为 K。 |
| SAMP-02 | FAIL → PASS | 两个 0.5 概率的候选，P=0.5 时保留两项。新实现取累积概率首次达到 P 的最短前缀，完整词表和 Top-K 子集共用过滤器。 |
| SAMP-03 | FAIL → PASS | 大于零的合法温度 1e−40 直接缩放导致概率 NaN 并崩溃。提高计算精度并在锐化前减去行最大值，增加极小次正规浮点数的覆盖。 |

三项同一采样修复均由 CPU/CUDA 回归及独立的概率分布参考确认。全量 580 项通过、102 个子测试通过、2 项跳过（未提供可运行的原生 FA2/FA3 内核）。本轮新增确认缺陷 3、已修 3、未修 0。合并候选路径后，遇到并列或刚好命中概率阈值时，相同随机种子可以得到不同结果，固定种子普通生成对照一致。

| 领域 | 状态 | 能够得出的结论 |
| --- | --- | --- |
| 初始化、训练动力学 | PASS | 三层 GQA 的统计与方差参考相符，18 步训练中各层有有限梯度和更新。 |
| Base/SFT 目标与协议 | PASS | 真实 Base 重启逐位一致，SFT 数据指纹绑定、mask 和生成 prompt 验证通过。 |
| 数据分布 | PASS / NOT TESTED | 仅覆盖真实切片。单一来源、SFT 全部首两条消息，全量主题和采样不均未经验证。 |
| 生成与能力 | FAIL（能力门槛） | Base/SFT 的 16 道小样本能力题均为 0 分，贪心生成重复和 EOS 状态需随正式训练重测。 |
| 泛化与遗忘 | NOT TESTED | 两个极小检查点均未展现被评能力，无法量化成熟模型的能力保持。 |
| 隐私 | PASS（受控实验） / NOT TESTED（生产） | 合成 canary 训练后能逐字复现，测试能检测记忆，但未授权的隐私类别、数据来源与备份权限需单独审核。 |
| 校准 | PASS（计算） / NOT TESTED（发布） | 固定 test 948 tokens 上计算 NLL、Brier、ECE，命中为零，缺少正确预测置信度估计。 |
| 算法对照 | PASS / BLOCKED | SDPA、GQA、RoPE、Loss、KV 等走已有差分套件。原生 FA2/FA3 未实测。 |
| 无对应能力 | N/A | 单来源 SFT 无跨来源权重可比较。联合多任务的梯度干扰为 NOT TESTED。 |

正式训练前，三个采样缺陷已修复。项目可进行目标规格的预跑。正式训练或发布验收应先有可学会且独立的能力集及 Base 成熟得分，再做多种子 Base → SFT 能力保留，覆盖真正长上下文和未经训练的表达。原始语料、训练配方和模型容量风险见专项报告。云端测试日志保留在源码目录上级。

- [初始化](INITIALIZATION_AUDIT.md) · [训练动力学](TRAINING_DYNAMICS_AUDIT.md) · [目标](OBJECTIVE_ALIGNMENT_AUDIT.md) · [数据](DATA_DISTRIBUTION_AUDIT.md)
- [模板](CHAT_TEMPLATE_AUDIT.md) · [遗忘](CATASTROPHIC_FORGETTING_AUDIT.md) · [生成](GENERATION_COLLAPSE_AUDIT.md) · [泛化](GENERALIZATION_AUDIT.md)
- [隐私](PRIVACY_MEMORIZATION_AUDIT.md) · [校准](MODEL_CALIBRATION_AUDIT.md) · [算法](ALGORITHM_EQUIVALENCE_AUDIT.md) · [技术债](TECHNICAL_DEBT_AUDIT.md)


云端证据包括 round5-tests.xml、round5-baseline.log、round5-base.log、round5-sft.log、round5-train-probe.log、round5-behavior-before.log、round5-behavior.log、round5-multiturn.log、round5-aux.log、round5-math.log。两份本轮修改的源码/测试文件经 LF 规范化的 SHA256 在本地与云端相同。
