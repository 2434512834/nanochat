# 训练与对照实验

在 WSL Linux 项目根目录运行。以下两条命令只预览任务，添加 `--execute` 后才启动训练，执行时需要新的输出目录、已训练的分词器和数据集。

```bash
.venv/bin/python -m scripts.scaling_law runs/equal_compute.json --output out/compute
.venv/bin/python -m scripts.ablation runs/paired_dsa.json --output out/paired
```

- `target_flops` 使用正整数列表，与 `steps` 互斥。每个预算向下取整到完整更新，报告中 `estimated_flops` 为模型估算，`relative_error` 为相对目标偏差。不同架构的实际耗时可能差异很大。
- `seeds` 同时控制模型初始化和数据打乱。每个变体与同种子基线做差，`delta_bpb_stats` 给出均值和样本标准差。负值表示 BPB 下降。单种子的标准差为空。
- DSA 的 `--dsa-score-gap` 保留 Top-K 内与最高分差距不超过阈值的键，候选形状仍固定。阈值为零只保留并列最高分，省略时不裁剪。QSA 的 `--qsa-adaptive` 配合 `--qsa-multiscale` 按局部得分差距调整平滑程度。
- `scripts.moe_diagnostics --gradients` 对每篇文档计算下一词平均损失。各领域的 `gradient_l2` 为每个专家跨文档梯度平方和开根号，受文档数量影响。与 `domain_lift` 和路由计数一起分析。

## 多阶段训练

`runs/iterative_cycle.json` 是模板。先替换数据路径、评测协议和硬件配置，再执行 `.venv/bin/python -m scripts.stage_pipeline runs/iterative_cycle.json`。模板中的 `self_improve` 默认在 CPU 上运行，按需改为 cuda。基础训练的 `--lr-phases` 按进度线性插值，替换原学习率曲线，恢复训练时沿用原配置。

在 base 后加入 indexer 阶段可将普通多头 Dense 注意力转换为 DSA。要求原始模型的 KV 头数等于查询头数。示例假设训练文件包含 100 条独立文档，验证文档分词后长于 128。阈值需根据验证集校准。

```json
{"mode":"indexer","train":"data/index/train.jsonl","validation":"data/index/val.jsonl",
 "steps":100,"convert_top_k":128,"initial_k":512,"lm_weight":0.1,"min_mass":0.65,"device":"cuda"}
```

已有 DSA 模型省略 `convert_top_k`。默认只更新索引器。正的 `lm_weight` 增加一次全模型下一词监督反向传播。索引目标由当前层的稠密注意力计算，联合训练时随学生更新。若需要固定旧模型约束，配置顶层 `continual_config`，示例见 `runs/continual/policy.json`。

复用 `cold_start` 阶段做推理冷启动。可连续配置多个 `distill` 阶段，每轮可使用不同教师和验证门槛。联合 RLVR 和 Agent 支持 `--episode-budget` 限制单次轨迹生成的总 token 数，默认 0 表示仅使用每轮和上下文上限。远程采样的 `--rollout-retries` 只重试超时请求，最多 10 次。严格数字任务可选 `numeric_strict`，只接受十进制数字，可带正负号和小数部分。

`self_improve` 从最后晋级的检查点开始。修复训练通过损失门槛后，还必须提高开发集准确率、保持各领域准确率，并通过主流程评测。矩阵的 `composite` 仅供查看，低值更好的指标转换为 1/(1+分数)，再与其他指标等权平均。任一门槛失败仍会拒绝。评测数据须独立，尤其要在外部排查预训练语料重叠。

`promoted.json` 指向最近通过的模型，`best.json` 按固定开发套件平均准确率选优。完成后重启同一计划会校验检查点并复用结果。中断时未完成的修复轮不会原地续训，再次启动会从常规阶段的晋级模型新建修复目录。
