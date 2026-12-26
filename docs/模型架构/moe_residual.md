# MoE 与残差实验

新建训练默认使用原有单路残差（`--residual-mode=standard`）。基础训练和正式配方生成器都可用 `--residual-mode` 选择 `attention`、`attention-gated`、`learned` 或 `streams`。`--residual-mode=streams --residual-streams=4` 选择四路残差。保留 `standard` 时可额外设置 `--residual-span 2 --gated-residual`，开启带门控的跨层残差。续训使用 checkpoint 保存的架构。

在 WSL 的项目根目录预览六组命令。加上 `--execute` 才会启动训练，执行前需准备好分词器和数据，并选择尚不存在的输出目录。

```bash
.venv/bin/python -m scripts.ablation runs/moe_residual_ablation.json --output out/moe-study
```

基线用 8 层，前两层为 Dense，后六层各有 64 个路由专家和一个全宽共享专家。每个 Token 选择 4 个路由专家，专家隐藏层宽度为 1024。N-gram 默认关闭。实验保持训练步数、Token 预算和随机种子一致，各组计算量仍有差异。

| 实验 | 与基线的区别 |
| --- | --- |
| attention | 每层通过可学习查询对当前位置的历层输入加权，深度方向总计算量随层数呈平方增长 |
| learned | 根据当前隐藏状态逐通道调节整个块的残差增量 |
| streams | 维护三条残差流，每层学习各通道的读取和写入权重 |
| latent | 先投影到 256 维再分发，合并后恢复到原宽度 |
| auxiliary | 关闭偏置更新，改用 0.01 的负载均衡损失 |

偏置更新速率由 `--router-bias-rate` 控制，默认 0，实验基线取 0.001。动态偏置只影响入选顺序。每次成功更新后按跨进程累计负载调整偏置，不能同时启用负载均衡损失。可单独设置 Router Z-Loss。训练日志中的 counts 按专家统计入选次数，一个 Token 贡献 K 次。

## 分片训练

已训练的 MoE 权重可在 CPT、蒸馏和 DPO 中使用专家并行。下面的示例需要设置源目录、步数和数据路径。

```bash
.venv/bin/python -m torch.distributed.run --standalone --nproc-per-node=4 \
  -m scripts.cpt_train --device cuda --parallel data --expert-parallel \
  --source-dir "$SOURCE" --source-step "$STEP" --train "$TRAIN" \
  --validation "$VAL" --steps 100 --save-every 20 --output-dir out/cpt-ep
```

每个进程持有连续的一段路由专家及其优化器状态。64 个专家分给四个进程时，每个进程持有 16 个。其他参数仍复制。进程数必须整除专家数。禁用 hard 采样，不要与 --cross-rank-experts 或 --ffn-sharding 合用。加载时每个进程需要能容纳完整 CPU 权重，保存时主进程汇总完整权重供普通推理使用。续训须保持原输出目录、进程数和训练选项，追加 --resume-step 指定已保存的步数。

## 分领域诊断

```bash
.venv/bin/python -m scripts.moe_diagnostics --source-dir "$SOURCE" --source-step "$STEP" --data domains.jsonl
```

每行包含 text 和 domain，例如 `{"domain":"code","text":"def add(a, b): return a + b"}`。domain_lift 按专家编号排列，表示该领域内的路由占比除以整个样本集中的占比。大于 1 表示相对偏好。全局未选中的专家记为 null。建议用相近 Token 数的不同领域样本比较，并用独立任务评测确认能力。
