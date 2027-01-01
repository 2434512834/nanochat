# 训练计算预算

BASE 默认使用历史估算 `matmul-plus-dense-window-v1`。做同口径的新实验时，可在 BASE 命令中加入 `--flops-estimate logical-training-matmul-v1`。`--target-flops` 以完整优化器更新为单位向下取整。启用 `--length-warmup` 时，预算规划和训练累计会使用各阶段的长度，并计入切分后不足一个完整小序列的尾段。运行记录保存估算版本和计划 FLOPs。续训沿用 checkpoint 中的版本和更新步数，缺少版本字段的历史 checkpoint 使用旧口径。Scaling Law 汇总要求比较组使用同一估算版本。

逻辑版以一次乘加为 2 FLOPs，线性投影的前向和两项反向乘法合计为每权重、每位置 6 FLOPs。Attention 的 QK 和 AV 合计为每一对可见位置、每个 Query Head 的每维 12 FLOPs。长度为 `T` 的完整 causal 行有 `T(T+1)/2` 对。窗口含当前位置的宽度为 `w` 时，取 `w <= T`，位置对为 `w(w+1)/2 + (T-w)w`。独立文档按每段分别计算并求和。

预算按完整 causal 行计算，让计划和累计可以在读取样本前确定。若已知 packed batch 的文档分段，可单独计算含 Document Mask 的矩阵乘法。下面的例子中，每行 8 个位置，第一行分成 3 和 5，第二行只有一个文档。

```python
report = model.compute_estimate_report(
    context_len=8,
    formula="logical-training-matmul-v1",
    batch_size=2,
    document_lengths=((3, 5), (8,)),
)
```

报告包含各层可见位置对、模块 FLOPs 和未估算项。覆盖 MHA、GQA、Gated Attention、训练时展开的 MLA，以及由支持层组成的混合布局。MoE 按每个输入位置路由到的全局活跃专家计费，另列 Router、共享专家及投影。MTP 根据各预测偏移的输入长度，逐次计入辅助解码器和共享 LM Head。可用 `mtp_document_lengths` 指定辅助路径的独立分段。DSA、QSA、Gated DeltaNet 等未覆盖路径返回已知小计及缺项，BASE 会拒绝用该逻辑口径为它们换算预算。

LM Head 采用实际投影宽度，含词表 padding。逻辑报告可分别传入 `lm_head_positions` 和 `supervised_positions`。SFT 的更新记录单列实际投影位置、有效监督位置及 LM Head 矩阵 FLOPs，按稀疏固定容量或该微批的 dense fallback 计数。SFT 的整体训练估算沿用旧口径。

逻辑报告的范围为模型矩阵乘法，排除非矩阵算子、内核填充、重算、优化器和通信。Profiler 交叉检查统计可见的 ATen `mm`、`addmm`、`bmm` 和 `baddbmm`，覆盖范围受后端及融合影响。下面的短程命令会生成报告。

```bash
python -m scripts.bench_attention --lengths 16 --names gqa-2 mla --dtype bfloat16 --repeats 1 --out artifacts/flops/attention-smoke.json
```

在 RTX 4060 Ti、PyTorch 2.9.1+cu128 的短程检查中，GQA 和 MLA 的 ATen 算子 FLOPs 合计各比逻辑前向估算低 2,228,224。报告中的差额用于排查覆盖范围，硬件执行量和训练速度需要独立测量。
