# 学习率、衰减与调度审计

> **历史归档提示**　下文保留当时的启动命令和结果。当前单卡计划请在仓库根目录使用 `bash runs/ampere.sh a100 --plan` 或 `bash runs/ampere.sh a800 --plan`。旧实验子命令请按对应版本复现。

本报告绑定 [总审计中的本地内容清单](FULL_REPOSITORY_AUDIT.md)。 **有条件通过**。真实 4060 Ti 的 20 次更新与分组重算一致。正式单卡仅验证构造的优化器、调度网格、恢复逻辑，未验证长程稳定性。

## 从实际参数组反推

WSL 运行 `bash runs/A800.sh --plan | python -m scripts.audit_text_lr`，其余同理。审计器解析 CLI，用 GPT 元张量建立实际参数组，比较 trainable ID 的并集、基数、每个矩阵的形状与倍率，再扫描每一更新位置。元张量可以证明归组和预算，无法证明显存够用或更新成功。原始输出包括分组 tensor 数、首末 LR 和权重衰减，见 [RTX](../../outputs/deep_text_audit/4060_full-lr.json)、[A100](../../outputs/deep_text_audit/A100-lr.json)、[A800](../../outputs/deep_text_audit/A800-lr.json)。两份正式结果逐字段相同。

设 B 为全局输入槽位，d 为宽度。BASE 的批量倍率 s=√(B/524288)，AdamW 词表与读出头再乘 w=√(768/d)。见 nanochat/training_config.py::base_batch_lr_scale、scripts/base_train.py::resolve_training_batch、nanochat/gpt.py::GPT.setup_optimizer。RTX 的 s=1/16，正式 s=1/√2。此次 RTX 9 组共 19 张量，正式 11 组共 327 张量，均无重复和遗漏。下面列出调度前峰值。

|参数|公式|RTX BASE|正式 BASE|正式 SFT 继承峰值|BASE 衰减|
|---|---|---:|---:|---:|---:|
|LM head|0.008sw|0.000866025|0.003464102|0.002771281|0.01|
|Embedding|0.3sw|0.032475953|0.129903811|0.103923048|0.001|
|残差系数|0.005s|0.0003125|0.003535534|0.002828427|0.05|
|初始层旁路系数 x0|0.5s|0.03125|0.353553391|0.282842712|0|
|smear、backout|0.2s|0.0125|0.141421356|0.113137085|0|
|Muon 各矩阵组|0.02s|0.00125|0.014142136|0.011313708|随步调度|

Muon 写入前再乘 √max(1,行/列)，见 optim.py::_muon_effective_lr。RTX 1024×256 上投影倍率 2，正式 5504×2048 上投影倍率 1.63936。三组 DSA 索引矩阵、标准方阵和下投影为 1。BASE AdamW 按上述组执行解耦衰减。正式 Muon 的初始系数为 0.28s × (12×113639424)/34359738368 = 0.00785784495，随后乘 (1+cos(πi/N))/2，最后一次 i=N−1 仍略大于零。RTX 设为 0。safe_muon_decay 防止极短预算把系数放大到翻转权重，恢复时拒绝危险系数。SFT 新训练默认不施加 AdamW 或 Muon 衰减。

## 离散调度与恢复

- BASE 在优化器更新 i=0…N−1 设置组 LR。正式 `lr_phases` 优先，按 i/(N−1) 在 (0,.05)、(.05,1)、(.7,1)、(1,.1) 间线性插值，首次到峰 i=6554，末次 0.1。常规 warmup 与 warmdown 参数此时不叠加。这是预热、稳定、衰减的 WSD 形状。RTX 走 decay.py::base_lr_multiplier，2 步预热，20 步末段共 13 次衰减，首、峰、尾为 .5、1、.05。两套零倍率步均为 0。
- 默认曲线支持 linear、cosine、sqrt。以剩余比例 r 表示，分别为 r、(1−cos πr)/2、1−√(1−r)，再映射到最终倍率。旧 checkpoint 沿用旧分母。自定义曲线两个端点都为 0 且中间有峰时，2 步预算可能采不到峰。本轮新增 validate_base_lr 检查折点相邻实际网格、所有训练组的上界及 FP32 表示范围。保留合法单组冻结、局部零 LR 和旧计划。正 LR 仍可能因低精度写回而丢失。
- SFT 按已完成步数 i/N 或已提交样本比例调度。默认初始峰值为 BASE 的 .8，前半程不变，后半线性衰减到边界 0。500 步第 500 次实际为 .004 倍，8 步末次为 .25 倍。正 warmup 保留历史有界 ε。终评和空监督窗口不额外更新。恢复读取已存峰值、进度与初始化选项。
- 已复现跨阶段丢失。BASE B=64 的 LM head 峰值 0.0003061862，经 CPT 原先丢失元数据，SFT 使用 0.004×√12×.8 ≈ 0.0110851。修复后实际 0.0002449490。通过 indexer 和每个 CPT 只传峰值、必要分组选项及源 ID，不跨阶段注入优化器矩。显式覆盖、旧 CPT 无元数据时的旧默认和 SFT 自身恢复路径保持兼容。旧 CPT 要得到新继承语义应从有谱系的父项重建。
- 索引器对选定参数用 AdamW，默认 1e−4。MID 七次重置优化器，峰值依次 2e−5、1.5e−5、1.5e−5、1.2e−5、1e−5、8e−6、5e−6。冷启动 5e−6，默认教师 KD、联合 RLVR、项目任务、可选 DPO 各 1e−5，修复轮 5e−6。stage_train.py::train_stage 对 u=1…N 取 h=max(1,ceil(.05N))，u≤h 为 u/h，否则线性从 1 降至 .1 或使用指定的非线性衰减。一步阶段倍率为 1。续训由 completed 与绑定配置重建，不依赖未保存的 scheduler 对象。

## 证据与边界

[20 步日志](../../outputs/deep_text_audit/rtx.json)每步逐组与实际倍率相乘的绝对差小于 1e−13。[小模型](../../outputs/deep_text_audit/cpu_chain.json)跨进程续训并对 SFT 继承逐组断言。tests/test_training_config.py、test_lr_policy.py、test_text_integrity.py、test_sft_trajectory.py 和 test_base_four_step_resume.py 覆盖预热、旧曲线、冻结、跨进程进度及参数状态。未根据短跑损失重设任何正式学习率。当前参数存在明确缩放假设，跨宽度和任务的最优性仍需多种子实验。
