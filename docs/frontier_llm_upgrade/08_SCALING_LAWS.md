# 规模与预算估计

基线、链路和九类风险见 [架构预检](06_MODEL_ARCHITECTURE.md)。本轮扩展容量估计，
不拟合未经验证的质量曲线。实际参数量由 meta 模型计数，运行时资源和训练时间只能按明确假设估算。

## 可重复的 CPU 命令

```bash
python -m scripts.frontier_capacity --json
python -m scripts.frontier_capacity --scale D32 --variant dsa --json
python -m scripts.frontier_capacity --scale 7B --scale 100B+ --variant gqa --variant moe \
  --context 12288 --batch-tokens 245760 --tokens 737280 --json
python -m pytest -q tests/test_frontier_capacity.py
```

默认 100M、300M、500M、1B、3B、7B、14B、32B、70B、100B+、200B 和 D32，
每种深宽均构建 GQA、DSA 与八选二 MoE。前十一项是按 GQA-4 近似总参数量命名的档位。
D32 按 32 层和宽度 2048 命名。MoE 沿用当前档的每专家 FFN 宽度，因此总参数规模会显著大于档位名称。
以每行 `total_params` 为准。`architecture_flags` 便于重建形状，不是完整训练命令。
`--json` 只向标准输出写一个 JSON 对象。未提供 `--tokens` 时按一个完整更新估算。

## 读数与假设

| 字段 | 计算口径与不确定性 |
|---|---|
| `total_params`、`non_embedding_params` | 真实 meta 张量计数。非嵌入量扣除输入端查表权重，保留独立输出头 |
| `active_params_per_token` | 总参数减去该 Token 未选中的路由专家，含完整嵌入表。另列 `active_routed_params` 和排除查表的 `active_matmul_params` |
| `estimated_flops_per_token` | `ModelStats.estimate_flops` 计算前反向矩阵运算和注意力全窗口近似。稀疏索引、重算、优化器和真实稀疏工作量不在该值中 |
| `weights`、`gradients` | 未分片副本，各按每参数 4 字节估算。BF16 计算不代表参数和梯度各只有 2 字节 |
| `optimizer_state` | 采用原生 Muon + AdamW 的状态代理。矩阵使用 FP32 动量及每个矩阵长边长度的因子化二阶矩，其他参数使用两份 FP32 矩。未计临时矩阵、分块与额外对齐 |
| `activations_proxy` | 每卡微批 Token 数乘以层数、BF16 字节数以及 4 倍隐藏宽度加每个所选专家两份 FFN 宽度。未模拟自动微分保存张量和重算 |
| `attention_dense_scores_proxy` | 单层全窗口 FP32 得分矩阵的理论体积。融合实现可能从未分配该张量 |
| `attention_unblocked_dsa_kv_proxy` | 单层未分块 DSA 取出全部所选 BF16 K 和 V 的理论体积。真实分块实现不需要同时持有全部数据 |
| `allreduce_sent_per_rank_per_step` | 默认单卡为零。可用 `--replicas` 做纸面估计，假设完整梯度一次环形归约，单卡发送量按梯度字节乘 2(R−1)/R。无通信执行或专家分发估计 |
| `checkpoint_payload`、`old_plus_new_checkpoint_payload` | 权重加优化器状态的张量载荷。假设同盘原子重命名并保留一个旧文件，峰值代理为两份载荷。还须另算元数据、序列化、临时文件、备份和余量 |
| `estimated_seconds` | 默认为空。仅显式指定 `--assumed-tflops` 时按训练 FLOPs 除以假定的全机持续 FLOPs/s。没有默认硬件速度，未计数据、优化器、通信、验证、保存和恢复开销 |

以上临时显存项不能直接相加当成峰值。`persistent_training` 只包含权重、梯度和优化器状态，
不能作为真机试跑或磁盘放行凭据。`--context 12288` 配默认全局批量 262144 会拒绝，
另用 245760 才能在单卡微批 1 下整除，详见 [MID](10_MID_TRAINING.md)。

## 本轮 D32 形状与载荷

**PASS WITH LIMITATIONS**。Linux 单进程 36 项模型记录见 `raw/scale.json`，定向回归 9 项通过。
下表是同为 32 层、宽度 2048、窗口 2048、词表 32768 的 meta 参数计数和字节预测。

| 变体 | 参数总量 | 每 Token 激活量 | 常驻训练代理，字节 | 一份检查点载荷，字节 |
|---|---:|---:|---:|---:|
| GQA-4 | 1,551,892,570 | 1,551,892,570 | 19,162,744,224 | 12,955,173,944 |
| DSA | 1,762,000,986 | 1,762,000,986 | 21,684,585,888 | 14,636,581,944 |
| GQA-4 与八选二 MoE | 9,127,329,882 | 2,634,547,290 | 110,083,048,864 | 73,573,729,336 |

DSA 的模型和梯度各 7,048,003,944 字节，优化器状态代理 7,588,578,000 字节。
在微批 1 下激活代理为 2,516,582,400 字节，单层稠密得分代理 268,435,456 字节，
未分块稀疏 K/V 代理 2,147,483,648 字节。旧、新检查点张量载荷合计 29,273,163,888 字节。
这些数字没有包含训练瞬间峰值，也没有测量当前磁盘可用空间和恢复工作空间。
默认输出未使用任何假定的 GPU 速度，训练时间为空。

## 质量曲线与回退

单纯增大参数无法推出 Loss、BPB 或任务质量。现有 `scripts.training_plan.scaling` 需要
同一开发协议、至少 3 档参数量、3 档 Token 量和 6 个不同组合的有限正观测，
以 `L(N,D) = E + A N^-α + B D^-β` 拟合稠密模型。未达到该条件时不外推最优训练量。
后续应把同一数据切分、分词和预算下的多种子验证指标和各阶段实测耗时单独归档，
分开拟合 Dense 与稀疏模型。本工具无训练状态，异常时纠正输入再执行即可，回退只需停用该入口。
