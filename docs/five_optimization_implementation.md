# 五项优化：实现与本地验收

本阶段实现第 22、3、2、17、8 项的代码路径和本地验证。A800/A100 正式质量与吞吐对照尚未启动。

## 22. 上下文上限

- Checkpoint 保存 `context_policy.train_context_len` 和 `validated_context_len`。新训练完的 Checkpoint 也以 `validated_context_len=null` 保存。无验证记录时，默认运行长度不超过训练长度，并继续受 RoPE、最终 L 窗口、KV 和 Attention 后端约束；训练长度不是长上下文质量结论。
- 生成、CLI、Chat 生成与选择题评分、固定评测、CORE 评分共用 `nanochat.context_policy`。超限在模型调用和 KV 修改前报错；CLI 拒绝后保留原会话历史。
- 长上下文候选必须显式启用验证模式和候选长度。模型可在训练长度之外声明 `long_window`、`short_window`，但默认运行上限仍是训练长度。验证记录须绑定 Checkpoint ID、窗口、RoPE 容量、Attention 后端、协议版本和验证长度，才能把默认上限提升到已验证长度。
- 当前没有动态 RoPE/KV 扩容，也没有执行长上下文质量评测。

## 3. 完整训练步骤分析

`scripts.base_train` 的 `--train-profile-dir` 在编译与计时预热后启动 PyTorch profiler；每次成功完成整个梯度累积窗口和 optimizer 更新，才推进一次 profiler step。每个 rank 写入独立目录，包含 `trace.json`、`operators.txt`、`summary.json`。Trace 覆盖数据批次获取、前向、反向、有效目标归一、优化器更新与同步；`--train-profile-steps` 控制活跃步骤数。若运行在预热边界前结束，会提示未收集 trace。

```
python -m scripts.base_train ... --timing-warmup-steps=11 \
  --train-profile-dir=/tmp/nanochat-profile --train-profile-steps=3
```

`--profile-compile` 和原有稳态吞吐统计仍可同时使用。合成 GPU preflight 只用于候选准入，不能替代真实训练 trace。

## 2. Embedding 精度 A/B/C

`GPTConfig.embedding_precision` 随 Checkpoint 保存并跨 Base、SFT、RL 恢复。在 BF16 计算下：

| 组别 | WTE/VE 参数 | WTE/VE AdamW 动量 | Lookup 后激活 |
| --- | --- | --- | --- |
| A | BF16 | BF16 | BF16 |
| B | BF16 | FP32 | BF16 |
| C | FP32 | FP32 | BF16 |

LM head、矩阵 Muon 和标量组没有被这项精度策略改写。B 组的 optimizer state 加载会在 PyTorch 自动按参数 dtype 转换之前保留 FP32 动量，并检查参数组策略、状态形状和 dtype。FP32 计算下 A/B/C 的数值区别会缩小；FP16 的 GradScaler 路径仍保留 FP32 Embedding 参数，因此正式 A/B/C 比较应使用 BF16。

```
python -m scripts.base_train ... --embedding-precision=B --model-seed=42
```

恢复时显式传入冲突的精度、模型种子或结构参数会报错。Base 保存每个 rank 的 CPU/CUDA PyTorch RNG 快照，恢复后在模型、优化器与数据初始化完成时还原；数据洗牌继续使用独立的 `data_shuffle_seed`。这覆盖 PyTorch 全局 RNG，不承诺任意外部库的随机状态。
恢复还会沿用 Checkpoint 中的有效训练步数、batch、优化器调度和评测 token 数/频率；不会因 CLI 默认值而意外扩大最终评测。恢复步已经完成的评测不会重复运行，以保持后续随机状态。

## 17. FFN 宽度

`--ffn-expansion` 乘以实际 `n_embd`，再按 `--ffn-align` 向上取整；Checkpoint 保存最终整数 `ffn_hidden_dim`，不靠浮点比率重建权重形状。默认 `4.0` 和 `128` 在常用 128 对齐模型上得到原来的 `4 × n_embd`。`MLP.c_fc`、`MLP.c_proj`、参数量与 FLOPs 估计均使用最终形状。

```
python -m scripts.base_train ... --ffn-expansion=3.0 --ffn-align=128
```

SFT 保存完整 `asdict(model.config)`；RL 同样保存完整模型配置，并携带来源 Checkpoint、模型初始化种子和运行参数。未经训练更新、保持同一权重的 Base → SFT → RL 序列化往返应保持前向输出一致；真正执行 SFT/RL 更新后输出变化是正常的。

## 8. 有界架构候选与准入

`scripts.optimization_experiments` 对基线和最多 8 个额外候选生成静态报告，记录实际宽度、头数、KV 头数、FFN 维度、窗口、参数量、估计 FLOPs、每 token KV 字节数、宽度和 Muon 矩阵形状的 LR 倍率、模型与数据种子。可选 `--gpu-preflight` 在当前 GPU 对单个候选执行包含完整累积与 optimizer 更新的一步，记录实际显存、状态 dtype/字节数和耗时；它只准入形状/内存，不形成质量结论。

```
python -m scripts.optimization_experiments \
  --depth 4 --aspect-ratio 64 --head-dim 64 \
  --vocab-size 256 --sequence-len 128 --attention gqa-2 \
  --candidate 6:64:64 --output /tmp/candidates.json
```

正式等时质量比较时，必须事前冻结实际更新数、总 token batch、累积数、目标权重、LR/WD 调度、模型种子、数据种子、数据指纹和评测协议。不同结构会改变自动推导的 `weight_decay_scaled`、宽度 LR 倍率、Muon 矩阵倍率，因此报告要求逐个记录最终生效值，不能仅比较原始 CLI 参数。预算中止的候选不得进入完整调度排名；±5% 等时容差不能突破总 GPU 预算。

## 总 GPU 预算与恢复

Base 的 `--gpu-budget-hours` 是整次 campaign 的 GPU 小时上限；`--budget-spent-gpu-hours` 计入此前运行。启动前须从本地预跑给出正的 `--budget-expected-step-seconds`，并用 `--budget-reserve-seconds` 留出保存时间。每个完整更新前，rank 0 判断剩余预算并广播停止决策。预算不足时，不启动下一步；在已完成步数处保存 Checkpoint，标记 `budget_stopped`、`eligible_for_full_schedule_ranking=false`，跳过可能超预算的最终评测。若同一步的 Checkpoint 已发布且不可覆盖，预算中止状态写入关联的 ledger/run record。恢复时继承冻结的训练调度和预算；`budget_ledger.json` 在保存前预留额度、保存后记录实际消耗，`run_records/` 保留本次运行的结果，包括恢复后未产生新步数就停止的情况。

这个进程内检查在**步骤边界**生效。异常耗时的单步或设备挂起可能超过估时；正式 A800/A100 运行如果要求物理上绝对截止，还需在作业调度器设置外部截止时间。外部强杀可能无法优雅保存最后一步，所以应同时设置足够保守的步骤上界与保存预留。

## 本地验收与尚未运行的实验

在 WSL 的 `.venv` 运行：

```
.venv/bin/python -m pytest -q
```

本地测试覆盖上下文拒绝、Checkpoint 配置往返、B 组 FP32 动量恢复、FFN/窗口形状、profiler/预算 helper 和候选准入。正式 A800/A100 对照、长上下文质量验证、最终五项组合的吞吐与质量收益，须等实际数据集、目标模型和总 GPU 预算确定后再执行。
