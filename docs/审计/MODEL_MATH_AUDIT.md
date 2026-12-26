# 模型数学审计

**PASS WITH LIMITATIONS。** 原生小模型的 16 次更新均通过独立参考。另复现并修复 Qwen4 原始 logits 半精度交叉熵溢出，CPU 回归通过。此处不评价模型能力、全仓门禁或训练收敛。

基线与范围以 [全仓报告的本地 SHA-256 清单](FULL_REPOSITORY_AUDIT.md) 为准。按用户要求只审计本地文件，未读取版本库或远端。先核对 `docs/regression-audit-policy.md`、原配置与优化审计，再按配置 → 参数 → 逐层运算 → 掩码 → 损失 → 梯度 → 参数和动量状态逐项比较。修改前关注精度变化、共享权重、文档泄漏、首步因零投影导致的零梯度、空监督以及训练和生成语义分离。验收要求逐项比对并保留原路径的生成 dtype。GPU 和 KV 证据另见 [注意力与推理审计](ATTENTION_INFERENCE_AUDIT.md)。

## 1. 实际计算图

行号以本轮修复后的文件为准。核心文件为 `nanochat/gpt.py`，以下简写为 GPT。B、T、d、H、K、D、V 分别为批量、行长、宽度、查询头数、KV 头数、头宽和实际词表。

| 环节 | 参数、形状与方程 | 检查结果 |
|---|---|---|
| 宽度与头 | `nanochat/model_config.py:81–84,112–128` 要求 d≥24、d % H = 0、D=d/H 为偶数、H % K = 0 | 测 H=4、K=1/2/4。Qwen4 混合配置使用另一个头宽 2d/H，不能复用普通缓存尺寸 |
| 词嵌入与输出 | GPT:150–210,518–525 以补齐行数创建两个独立矩阵，输入 [B,T] 取 [B,T,d]，输出裁为 [B,T,V] | 指针不相同，测试 V=67 覆盖非对齐，补齐行也参与参数梯度比较。原生 logits 为 15 tanh(z/15)，Qwen4 返回原投影 |
| 初始化 | GPT:243–365 原生输入正态标准差 .8、输出 .001，注意力输入投影均匀边界 √(3/fan_in)，FFN 入口取其 .4 倍，两个分支末投影全零。Qwen4 有独立 .02 初始化 | 原始零投影下首步上游部分梯度为零是链式法则结果。另以非零投影及 smear 标量激活这些路径，避免只测到恒等变换 |
| 归一化与残差 | GPT:54–55,112–146,696–770 原生无仿射 RMSNorm。先归一化嵌入，加前一位置的嵌入乘门值，每层按 resid 和 x0 加权，再做 pre-norm 注意力残差、pre-norm MLP 残差。末端扣除中间层状态乘 backout 系数，随后 RMSNorm | 两层逐层输出与参考比对，第一层是两层模型的 midpoint。门只读当前前 24 通道，跨段门清零。Qwen4 的流式残差另由专项测试覆盖 |
| 旋转与注意力 | GPT:370–422,653–679，`nanochat/attention_common.py:17–25,77–116`。Q 为 [B,T,H,D]，K/V 为 [B,T,K,D]。按两半做 (a cos+b sin, b cos−a sin)，原生 θ=100000，仅旋转 Q/K，随后按头 RMSNorm 并各乘 1.2，打分再除 √D | 逐头显式 owner=floor(h/(H/K)) 对照 GQA，不依赖 SDPA 的分组实现。Qwen4 部分旋转另见 `nanochat/attention/qsa.py:19,35–51`，保留未旋转尾部，未用本次 FP64 参考覆盖该分支 |
| 掩码 | GPT:399–422,653–679，`nanochat/flash_attention.py:233–336`。可见条件为同连续段、j≤i、i−j≤left。末层强制长窗 | 测首层 left=3 即最多含自身 4 项，末层全长。相同文档编号在另一段重新出现仍隔离，段首重置局部 RoPE。标签由调用端另遮断跨段预测 |
| FFN 与损失 | GPT:58–69,72–95,780–823。FFN 先投影到 72，分别测试 ReLU² 或 gate·sigmoid(gate)·value。原生监督过滤 −1，以有效位置总数作分母 | 参考独立计算 logsumexp 减目标分数。空窗保持连接计算图的零，额外测稀疏与分块投影。跨微步与多卡归一化另见总报告 |

## 2. FP64 独立对照

[测试源码](../../tests/test_gqa_fp64_reference.py) 直接使用真实 GPT 的初始 FP32 参数副本，随后自行构造全套双精度方程。未调用产品的注意力、RoPE、掩码、归一化、损失或优化器来求参考值。参考用 PyTorch 的自动微分求导，未另写自动微分引擎。RMSNorm 明确使用 FP32 方程的 ε=2⁻²³，幂、平方和、三角函数、归一化及累加全程双精度。真实侧调用 GPT.forward 取得逐层与最终输出，另传 targets 执行 backward，并以 torch.optim.SGD 更新。参考侧按 v←0.8v+g、w←w−0.04v 更新。该步长只用于隔离模型与梯度差异，正式 Muon/AdamW 另见 [优化器审计](OPTIMIZER_AUDIT.md)。

seed=42，B=2、T=13、上限 16、d=32、D=8。每步重抽同一对照批次，按位置与分段边界屏蔽标签。第一组保留原生初始化，其余三组为两处输出投影设置标准差 .04 且 smear_lambda=.21。首末步如下。误差 max 为绝对最大值，rel 为展平向量差的 L2 范数除以参考 L2 范数，下限 1e−30。更新指真实写回后的参数差，累计更新相对原始参数计算。

| 组 | 步 | CE | FP64 CE | logits max | 梯度范数 | 梯度 max | 更新范数 | 更新 rel | 累计 rel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GQA 原始 | 1 | 4.20582104 | 4.20582126 | 3.95e-9 | 1.23701 | 4.33e-8 | 0.049480 | 9.10e-6 | 9.10e-6 |
| GQA 原始 | 4 | 4.20575142 | 4.20575175 | 5.10e-8 | 1.25595 | 2.91e-8 | 0.076438 | 9.67e-6 | 5.79e-6 |
| GQA 分文档 | 1 | 4.20181179 | 4.20181215 | 6.93e-9 | 1.35174 | 3.70e-8 | 0.054070 | 1.07e-5 | 1.07e-5 |
| GQA 分文档 | 4 | 4.20449018 | 4.20448995 | 4.31e-8 | 1.37047 | 3.89e-8 | 0.083873 | 1.02e-5 | 6.12e-6 |
| MQA 分文档 | 1 | 4.20620441 | 4.20620515 | 3.52e-9 | 1.30712 | 3.90e-8 | 0.052285 | 1.21e-5 | 1.21e-5 |
| MQA 分文档 | 4 | 4.21083689 | 4.21083735 | 5.79e-8 | 1.38423 | 4.34e-8 | 0.082104 | 1.06e-5 | 6.12e-6 |
| MHA 连续 | 1 | 4.20530748 | 4.20530733 | 7.12e-9 | 1.24016 | 3.47e-8 | 0.049606 | 1.31e-5 | 1.31e-5 |
| MHA 连续 | 4 | 4.20348930 | 4.20348911 | 3.80e-8 | 1.23831 | 3.25e-8 | 0.076732 | 1.17e-5 | 7.19e-6 |

覆盖全部 16 步的最大绝对误差分别为 logits 5.788e-8、CE 7.322e-7、梯度 7.438e-8、动量 7.092e-8、累计参数变化 2.806e-7。逐值断言的绝对/相对容差为隐藏层、logits 与 CE 3e−6 / 2e−5，梯度与动量 1e−6 / 2e−5，参数差 5e−7 / 2e−5，另要求每步与累计变化相对 L2 小于 2e−4。所有步变化范数必须非零且有限。[全量逐步记录](../../outputs/attention_math_4060ti_audit.json) 的 cpu_fp64_cases 保留中间两步。

## 3. P1 已修复 · 半精度原始投影的损失溢出

**触发。** GPT._project_logits 在 Qwen4 下保留低精度，原 GPT:58–65 的 _supervised_cross_entropy 先按该 dtype 汇总再除有效数。对 16384×128 的全零 FP16 logits、全零目标，每位置约 ln(128)，总和约 79495.7，超出 FP16 最大有限值 65504。训练损失会失效，即使梯度有限。原生经 FP32 softcap 的路径不触发此例。

| 输入 | 原 mean / sum | 修复后 mean / sum | 修复后 mean 的梯度范数 |
|---|---|---|---:|
| FP16 | inf / inf | 4.852030277 / 79495.6641 | .007778335 |
| BF16 | 4.84375 / 79360 | 4.852030277 / 79495.6641 | .007778335 |
| FP32 | 4.852030277 / 79495.6641 | 同左 | .007778335 |

**处理和影响。** GPT:58–69 只在 CE 前提升 FP16/BF16，保留 FP32、FP64 和生成返回值。密集、稀疏、分块以及使用该损失的辅助目标共享修复。`eval/core_eval.py:151–172` 的 forward_model 和 `eval/loss_eval.py:274–287` 的 SFT 评估也在逐位置打分前提升，避免先舍入再累积。原评测按位置算 CE，未将训练的求和溢出归因于原评测。CORE 以 reshape 支持非连续布局。教师与强化学习部分独立的打分路径见 `nanochat/training_routes/distillation.py:8–24`、`nanochat/training_routes/policy.py:72–79`，原已显式 float。未改变模型字段、序列化参数、优化器结构、生成精度或分词规则。半精度损失可能需额外 FP32 临时存储，受影响路径的 GPU 显存、长程收敛与断点数值连续性未在本节验证。旧半精度结果不能假设逐位可复现。

**回归。** [测试](../../tests/test_raw_logits_precision.py) 检查三种 reduction、全部输入梯度、实际 Qwen4 LM Head 原始 dtype、无效标签、空监督、稀疏投影、分块重算、CORE 末位 NaN 与 SFT CE。合格条件是大窗口结果和逐元素梯度等于显式 FP32 对照转回梯度 dtype 后的结果，生成输出不变。GDN 相关旧基线及修复见 [配置审计增补](LLM_CONFIG_AUDIT.md)。

## 4. 实际执行

WSL Linux，Python 3.12，PyTorch 2.9.1+cu128，OMP_NUM_THREADS=1，CPU 独立验证。命令如下。

```bash
CUDA_VISIBLE_DEVICES=-1 NANOCHAT_OFFLINE=1 HF_HUB_OFFLINE=1 python -m pytest -q -rs --tb=short -p no:cacheprovider tests/test_raw_logits_precision.py tests/test_gqa_fp64_reference.py tests/test_loss_eval.py tests/test_core_eval_validity.py tests/test_qwen4_residual_parity.py tests/test_sparse_lm_head.py tests/test_p1_chunked_softcap.py
```

78 通过、15 跳过。跳过为 CUDA 的评测 2、Qwen4 1、融合 CE 12 项。另在 4060 Ti 运行原生 BF16 与 Triton 探针，不能替代上述半精度原始投影 CUDA 回归。未覆盖 MoE、多流、DSA、QSA、推荐学习率和多卡整体数学等价，未宣称全模型变体均有 FP64 独立证明。
