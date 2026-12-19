# Nanochat 训练扩展与验证

所有命令在 WSL 项目根目录执行。新架构项只在新训练时选择，恢复训练沿用检查点绑定的配置。

## 架构与兼容性

- N-gram Embedding 默认关闭，等价于 `--ngram-buckets 0`，不创建参数，也不改变原有配置摘要。显式传入 `--ngram-buckets 65536` 开启相邻双 Token 哈希表。表大小至少 2，新增参数量等于桶数乘隐藏宽度。哈希存在碰撞。新表零初始化，使用词嵌入优化器组。独立文档首位屏蔽历史，缓存保留上一 Token。该功能与 Value Embedding 无关。
- `--residual-span 2 --gated-residual` 用当前和起始残差的点积均值控制插值。未开启时保留原有残差策略。
- CSA2 精细注意力按 64 个查询分块，只收集选中压缩项与最多 7 个局部位置。索引评分、排序以及完整可见性掩码仍有长序列成本。

## DSA 索引器训练

需要一个已有 DSA 索引器的模型。命令不负责给普通 GQA 检查点新增参数。训练、验证各使用单独 JSONL，每行如 `{"text":"一条完整文档"}`，每行截取至模型上下文上限。验证文档分词后必须长于最终 Top-K。以下路径和覆盖率门槛仅为示例。

```bash
.venv/bin/python -m scripts.indexer_train --source-dir checkpoints/dsa --source-step 2000 \
  --data data/index-train.jsonl --validation data/index-val.jsonl --initial-k 512 \
  --min-mass 0.75 --output-dir outputs/indexer --device cuda
.venv/bin/python -m eval.attention_quality --source-dir outputs/indexer --source-step 100 \
  --data data/index-test.jsonl --device cuda
```

每条训练文档更新一次，示例假设有 100 条。冻结主干，逐个查询块从当前层 Q/K 计算因果稠密注意力，按头平均后训练索引分布。教师使用当前模型的隐藏状态。预算从 initial_k 线性收缩到检查点原预算。独立训练产生仅含模型权重的检查点，后续 CPT 可联合优化。质量输出含 KL、选中位置覆盖的稠密概率质量、Top-K 召回率和查询数。短前缀也计入均值。评测命令逐文档报告，晋级按验证集查询数加权。

在 v2 流程的 base 与 cpt 之间可插入以下阶段。重新执行时校验父检查点与训练、验证文件摘要。若需联合训练，继续添加 cpt 阶段。

```json
{"mode":"indexer","steps":100,"device":"cuda","initial_k":512,"min_mass":0.75,
 "train":"data/index-train.jsonl","validation":"data/index-val.jsonl"}
```

## MoE 和训练策略

- `scripts.cpt_train` 在 torchrun 多进程下增加 `--parallel data --cross-rank-experts`。每个进程计算一组专家，通过可微 All-to-All 往返传递 Token。权重和优化器状态仍复制，专家数须整除进程数。关闭重计算和 hard 采样。单进程已有 `--ffn-sharding tp` 和 `--ffn-sharding ep`，不能与该选项混用。
- `.venv/bin/python -m scripts.moe_diagnostics --source-dir checkpoints/moe --source-step 100 --data data/probes.jsonl` 按可选 domain 字段汇总各层路由次数、未使用比例、峰均比、路由熵与置信度。样本不足时未命中不代表专家坍塌。
- 在线蒸馏需同时指定教师、`--soft-weight 1 --on-policy-fraction 0.5 --student-candidates 3`。候选范围 1 到 16，默认 1。多候选使用当前蒸馏目标挑选分歧大的回答。需要正确性筛选时另用拒绝采样。
- RLVR 联合训练可在已有 sampling schedule 上加 `--adaptive-tasks`。训练成功率的滑动均值从 0.5 开始，更新系数为 0.1，采样权重乘以 1.5 减去该均值。保存和恢复该状态，不使用验证答案调权。
- 能力保持可沿用 CPT 的 `--replay`、`--replay-fraction` 和 `--replay-validation`。v2 开发集按各项历史最佳分数控制累计回退。固定准确率任务可配置 `"confidence_z":1.96`，用 Wilson 下界检查 floor。样本数太少可能无法通过门槛，需预先校准。

## 交互 Agent

以下是一行训练样例。教师参考路径用于验证环境可达性，在线模型每回合输出一个动作，允许不同路径到达目标。非法动作不改变状态并消耗一次机会。拒绝采样只保留全程合法的成功轨迹。环境是有限状态图，不执行外部命令。

```json
{"prompt":"从入口出发，可选 direct 或 left，走左边后用 right 到终点。","answer":"[\"direct\"]","verifier":"agent","environment":{"interactive":true,"initial":"entry","goal":"end","max_steps":3,"transitions":{"entry":{"direct":"end","left":"other"},"other":{"right":"end"}},"observations":{"other":"现在位于左侧。"}}}
```

## 九组实验

```bash
.venv/bin/python -m scripts.attention_smoke
.venv/bin/python -m scripts.ablation runs/attention_ablation.json --output outputs/attention-trials
```

第一条用 CPU 做短序列训练检查。第二条默认只生成计划，确认数据与计算预算后加 `--execute`。九组均关闭 N-gram。规模网格沿用 `runs/scaling.example.json`。

以下记录来自一次 WSL CPU 合成等差序列训练。模型均为四层、宽度 64、上下文 48，固定随机种子，32 次 AdamW 更新，每组 6144 个训练位置。验证序列独立采样，可能与训练序列重合。参数量和计算量不相等，结果不能用于通用语言能力排名或生产选型。

| 方案 | 参数量 | 初始验证损失 | 最终验证损失 |
|---|---:|---:|---:|
| baseline | 188450 | 4.1589 | 1.9214 |
| local | 188450 | 4.1589 | 1.8472 |
| mla | 184354 | 4.1591 | 1.9426 |
| dsa | 223266 | 4.1593 | 1.9374 |
| gated_dsa | 230434 | 4.1585 | 2.0066 |
| gdn_qsa | 230178 | 4.1591 | 1.5628 |
| kda_dsa | 241186 | 4.1593 | 1.5664 |
| gdp_mqa | 273186 | 4.1607 | 1.4888 |
| csa2 | 179746 | 4.1592 | 1.8961 |
