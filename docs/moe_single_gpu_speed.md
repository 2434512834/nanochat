# 单卡 MoE 训练测速

## 正式训练入口审计

在 WSL、RTX 4060 Ti、PyTorch 2.9.1+cu128、FlashAttention 2.8.3 上核对了
`scripts.base_train`。使用测试夹具 `tests/test_base_signal_resume.py` 的微型
Parquet 数据和 265 词表，单层 MHA、维度 128、BF16、4 专家 Top-2，
2 × 64 tokens，每步累积两次，Muon + AdamW，独立文档。每组运行 26 步，
舍弃前 11 步，以下为训练日志的稳态输入吞吐。这个小样本包含数据加载开销，
仅用于检查默认路径。不可与下方 8192 词表的合成基准直接比较。

| 运行方式 | 稳态 tokens/s | 峰值分配 MiB |
|---|---:|---:|
| NANOCHAT_CUDA_GRAPH=0，torch.compile | 6,529 | 53.77 |
| 默认前向和反向图捕获 | 9,110 | 73.50 |

验证了三处捕获问题。FA2 变长边界计算移至图外，路由计数在新窗口重新绑定并清零，
无随机操作的重计算在捕获时跳过 RNG 状态读取。另跑 26 步组合训练，
包含 MTP、路由辅助损失、分块损失和整层重计算。独立的两模型对照使用 513 词表、
动态学习率及路由偏置，每步两次累积，6 次 Muon + AdamW 更新后各步最大参数差为 0。

## 合成基准

在 WSL 或 Linux 的项目根目录运行。使用项目的 CUDA 版 PyTorch 和 Triton。

```bash
MOE_STEPS=30 MOE_ROUNDS=6 MOE_CASES="0 1 2 3 4 5 0" \
  .venv/bin/python -u -m scripts.bench_moe_speed
MOE_BATCH=4 MOE_STEPS=20 MOE_ROUNDS=6 MOE_MODES="ce graph" DENSE_MODES="ce graph" \
  MOE_CASES="0 1 2 3 4 5" .venv/bin/python -u -m scripts.bench_moe_speed
.venv/bin/python -m pytest -q tests/test_moe_grouped.py
```

4060 Ti 原始记录见 [batch 2](moe_4060ti_b2.txt) 和 [batch 4](moe_4060ti_b4.txt)。
第二条命令每轮 20 步，仅比较融合损失与图回放，未在末尾重复稠密基线。

按顺序测稠密、4 专家 Top-2 × 1024、Top-1 × 2048、Top-2 × 2048、
Top-2 × 768、Top-1 × 1024，最后复测稠密。前两种 MoE 与稠密每个
token 的激活 FFN 宽度均为 2048。其余配置改变了计算量，需另测验证损失和收敛。

模型为 4 层，维度 512，8 头 SDPA，词表 8192，ReLU²，BF16。
默认每步 2 × 1024 个 token，使用随机输入和下一 token 标签。
每种模式轮流在同一个持续更新的模型上训练，使用相同的批次序列，权重随更新变化。
每轮 30 步，舍弃第一轮，取余下五轮平均步耗时的中位数。
计入前向、反向、梯度清零和 fused AdamW 更新，不计数据加载、编译和图捕获。
用 MOE_BATCH 修改批大小。跨 GPU 比较时保持配置不变。

| 模式 | 计算路径 |
|---|---|
| dense | 原始稠密 FFN 与 PyTorch 交叉熵 |
| local | 普通逐专家执行，使用固定长度路由计数 |
| grouped | Triton 分组线性层 |
| fused | grouped 加融合的 ReLU² 和 Top-1/2 结果合并 |
| ce | 在 fused 或 dense 上融合 softcap、交叉熵及梯度缩放 |
| graph | 在 ce 上用 CUDA Graph 回放整个固定形状训练步，包括更新参数和输入拷贝 |

以上为历史实验。当前 BASE 使用[型号文件及严格开关](gpu_profiles.md)，测速脚本单独设置各实验的开关。

- `--grouped-gemm off` 关闭分组计算。启用时要求同卡、2 至 16 个专家、
  64 对齐、标准线性层、FP16 或 BF16，且 CUDA 计算能力至少 8.0。
- `--moe-fusion off` 关闭额外融合。启用时要求没有共享专家且使用 Top-1/2，
  专家输入宽度不超过 8192。输出按原始 token 顺序聚合，保留所有路由。
- `--fused-ce off` 关闭融合损失。启用时要求 CUDA、Triton 和同设备 int64 标签。
  支持词表填充、-1 忽略标签、分块、路由辅助训练及 MTP。词表超过 16384 时分块扫描词表。
  单次投影有效 logits 元素数须小于 2^31。稀疏监督专用路径需要关闭融合损失。
- `--cuda-graph off --compile-projection off --compile-rmsnorm off` 关闭图捕获和局部编译。
  单卡 FA2/SDPA MHA、GQA 默认预热三个微批次，随后捕获前向和反向。
  FP8、分布式、持续学习和无法分组的 MoE 需显式关闭图捕获和局部编译。
  变长 FA2 的边界计算留在图外，严格开启时超过捕获容量的批次会报错。
  优化器、学习率调度和路由统计汇总在图外。显式 merged-graph 模式必须允许图捕获。
  基准脚本中的 graph 还捕获了固定参数的 AdamW 更新，不能直接推算正式训练吞吐。

相关实现可参考 [ScatterMoE](https://github.com/shawntan/scattermoe/blob/main/scattermoe/kernels/ops.py)、
[MegaBlocks](https://arxiv.org/abs/2211.15841)、
[Liger Kernel](https://github.com/linkedin/Liger-Kernel/blob/main/src/liger_kernel/ops/cross_entropy.py)
和 [PyTorch CUDA Graphs](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/)。
