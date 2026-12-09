# NanoChat 训练系统审计发现

| 编号 | 优先级 / 类型 | 证据与影响 | 本轮措施 |
| --- | --- | --- | --- |
| F01 | P0 确定性数学错误 | [MID](../../scripts/mid/mid_train.py) 的 Git 基准对每个 microbatch 求 mean，再除累积步数。100 和 10 个有效 token 的 microbatch 各占一半，窗口内的正确权重为 100/110 和 10/110。期初工作树已有 token-sum 修复，先按 nominal divisor 缩放，再按全局有效数调整、同步和裁剪。 | 扩展真实入口的回归到 1/2/4 个 microbatch，比较 loss、所有参数梯度、总范数、参数和 AdamW state。 |
| F02 | P0 确定性数值缺陷 | [RL replay](../../scripts/rl/chat_rl.py) 原保护只检查 log-prob 和梯度。标量目标或累积和可以为 Inf 而导数依然有限，如有限目标加 Inf 常量。 | 增加 minibatch objective 和 policy/critic 累积和检查，在进入 optimizer 前跨 rank 拒绝。 |
| F03 | P0 可观测性缺口 | [ChatML](../../nanochat/protocol/chatml.py) 的 reasoning、answer、assistant header 和结束 token 共用二值 mask。长度决定各段在总 loss 中的占比。原训练报告无法分辨答案和推理 loss。 | 共用训练渲染器，增加区域 CLI。训练仍按原二值掩码计算。 |
| F04 | P0 设计缺口 | [BASE packer](../../nanochat/data_loaders/dataloader.py) 已跟踪配置 mix 的 packed target tokens。启用 BASE 边界掩码时，统计包括后来被 loss 屏蔽的目标。MID 用 shard weights，未传组件映射。[SFT mixture plan](../../tasks/sft_mixture_config.py) 用确定性采样及 token 长度估计，best-fit、重复和截断可改变最终比例。 | BASE 有部分观测。三阶段的已提交更新统计、每源样本/重复/过滤和 per-source loss 待补。 |
| F05 | P0 恢复缺口 | [MID](../../scripts/mid/mid_train.py) 在 FP16 拒绝 exact resume，因 GradScaler 未保存。[SFT](../../scripts/sft/chat_sft.py) 会重建 FP16 scaler，入口允许恢复游标。训练脚本没有统一持久化 Python、NumPy、Torch CPU 和 CUDA RNG。 | 验证确定性 CPU 路径。FP16 exact resume 与随机算子需要版本化状态协议及历史 checkpoint 验证。 |
| F06 | P1 设计缺口 | MID/SFT 的 best 按验证 BPB，[RL](../../scripts/rl/chat_rl.py) 的 best 按 Pass@1。已有独立生成评测模块，缺少同一独立套件绑定的跨 checkpoint 对比。 | 保留现有选择规则。最终报告给出联合判定设计。 |
| F07 | P1 待实验假设 | 推理 token 变多会降低答案 token 在总 loss 中的份额。答案正确率、对话保留率以及重复输出需要独立对照。 | 分段诊断已实现，模型质量待测。 |
| F08 | P2 性能待测 | vocab 投影、数据打包/H2D、checkpoint I/O、prefill 和 decode 有独立开销。GPU 后端依赖形状、dtype 和安装环境。 | 最终报告给出成本、兼容约束和测量方案。 |
| F09 | P0 已复现的恢复阻断 | [MID 训练契约](../../scripts/mid/mid_train.py) 把 `configuration.load_optimizer` 当成固定项。以 `--load-optimizer=0` 创建的 MID lineage 仍会保存自身优化器，恢复入口又要求 `--load-optimizer=1`。第 2 步保存后重启会被该字段拒绝。 | 对 exact resume 使用 SFT 同样的忽略路径。仍校验原契约指纹、其他配置、恢复权重、优化器 state 和游标。 |

## 数据完整性

- BASE 和 MID 将训练、验证 Parquet 绑定到内容指纹与审计报告。迭代器过滤 null、空串和纯空白，保存有效文档、裁剪和跳过计数。`carry_remainder` 对重复 overlap target 写入 `-1`。受控用例覆盖排序和恢复。[Parquet loader](../../nanochat/data_loaders/dataloader.py) · [过滤回归](../../tests/training/test_parquet_text_filter.py) · [packing 回归](../../tests/training/test_base_packing.py)
- SFT 本地 reader 规范化别名、角色和 Unicode，拒绝非法结构。生成 prompt 投影会移除任务顶层答案字段及末条 assistant 真值。ChatML 截断会搜索能完整容纳的最近对话轮，最后一轮仍过长会报错。已有精确重复和跨 split prompt/受监督上下文泄漏检测。正式语料答案的事实准确率和独立能力集污染需冻结样本后复核。[SFT records](../../nanochat/post_training/sft_records.py) · [ChatML](../../nanochat/protocol/chatml.py) · [SFT 数据审计](../../tasks/sft/sft_audit.py)
- 在每次已提交更新后汇总来源统计。每源记录样本及唯一记录数、重复出现次数、过滤数、实际输入 token、CE 有效目标数及 loss numerator。另记录 padding、边界 mask 和无法归属的历史 token。比率使用同一窗口和同一口径的全局分母。加权 BASE 另记录归一化用的权重和。
- 合成回归将等权 shard 配为长短两类文本，验证较长来源实际占比更大，且来源计数之和等于 packer 保留的目标数。快照恢复后的下一批 token 和来源统计逐值一致。[双来源 packing 回归](../../tests/training/test_parquet_text_filter.py#L107)

## RLVR 奖励与推理

- Policy 按全局有效 response tokens 归一化，critic 按全局 replay sequence 数归一化。训练追踪 sampling 与 replay log-prob 一致性。启用组内中心化或 z-score 时，常值 reward 组优势为零。KL 和可选 critic 使用各自的信号。默认 token 级目标允许更长的有效 completion 提供更多 token。奖励可组合 verifier、process 和 RM，应以独立 outcome 检查信号质量。[RL 训练](../../scripts/rl/chat_rl.py) · [目标函数](../../nanochat/post_training/rl_objective.py) · [验证器](../../tasks/verifiers.py)
- 上下文位置、dense/paged cache、GQA、prefill/逐 token decode、采样边界、EOS 和 UTF-8 流式输出已有合成回归。重复率、正常结束率和输出长度有独立聚合器。真实 checkpoint 的循环输出和 EOS 学习情况需要按题、输出长度和采样分层实测。[引擎](../../chat/engine.py) · [cache 回归](../../tests/inference/test_attention_cache_audit.py) · [生成指标](../../scripts/evaluation/generation_metrics.py)

## 实现位置

- MID 的 `validate_training_contract`、窗口 token SUM、缩放和更新。[恢复校验](../../scripts/mid/mid_train.py#L772) · [累积循环](../../scripts/mid/mid_train.py#L1254)
- RLVR 的 replay 非有限标记与更新前同步保护。[replay](../../scripts/rl/chat_rl.py#L2309) · [数值保护](../../scripts/rl/chat_rl.py#L2422)
- SFT 的 ChatML 分区、mask 保持与独立 CE。[渲染](../../nanochat/protocol/chatml.py#L123) · [诊断](../../scripts/evaluation/sft_region_loss.py#L16)
