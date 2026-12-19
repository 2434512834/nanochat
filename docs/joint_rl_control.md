# 多任务联合强化学习

在 WSL Linux 项目根目录运行。默认训练行为保持兼容，通过 `--joint-policy` 启用新的控制器。示例模板为 `runs/joint_control.json`。替换已有冷启动模型、训练集、验证集和输出目录后执行

```bash
.venv/bin/python -m scripts.stage_pipeline runs/joint_control.json
```

## 数据、任务和验证

示例把 `--train` 映射为 train，把第二个 `--task agent 文件` 映射为 agent。继续追加 --task 并在 runs/joint_schedule.example.json 中补充权重即可增加任务。即使两个任务都用 exact 验证，它们也独立维护统计量。训练控制以数据集名称分组，验证报告按每条记录的 domain 分组，缺失时使用 verifier。请让验证集覆盖需要保护的全部领域，并采用与训练集隔离的问题和来源。

每行是受信任的 JSON 对象，示例为

```json
{"prompt":"计算 15+7，只输出数字","answer":"22","verifier":"exact","difficulty":0.2,"domain":"math"}
```

## 训练控制

- --task-controls 接受 JSON 对象。accuracy 是目标成功率，cost 是每个轨迹生成量与单轮 reply-budget 的比值，多轮时可大于 1。risk 是异常率目标，kl 是参考策略 KL 估计目标。后三种惩罚或系数按观察到的偏差更新。它们是软约束，不能保证每轮达标。
- 任务采样权重为当前课程阶段权重乘以有界的动态系数。难度在 0 到 1 之间，分低、中、高三档。先按 difficulty-start 对应的课程上限筛选，再优先采样成功率接近 50% 或访问不足的档位。不要同时打开旧的 --adaptive-tasks 或长度采样。
- 每个任务累计奖励均值及二阶中心矩。组内居中后除以该任务的历史标准差，下限为 0.05。统计包含重试和无奖励差异的组。多个数据并行进程先聚合统计再调整，单个进程无有效梯度也参与同步。
- 正 KL 目标需配正 --kl-coef，参考策略固定为阶段源模型。每个策略更新轮次按该任务实际动作 Token 更新 KL 系数。--turn-discount 控制跨轮终局优势折扣，最后一轮权重为 1，向前每轮乘一次折扣，跳过环境观察。这是折扣终局信用分配，没有单独训练步骤价值模型。
- 联合模式默认检测超过三次的重复行、控制字符、未结束的答案、重复状态动作和验证器与高分奖励模型冲突。学习型奖励只能为独立验证成功的答案加分。异常可产生惩罚，训练日志给出 risk、conflicts、suspicious 和 loops 等统计。零信号批次在重试耗尽后停止。
- --retention-every N 在 CPT、蒸馏、DPO 和 RLVR 阶段定期重新评测，并在保存前检查。各项与本阶段历史最佳值比较，准确率绝对跌幅默认最多 0.05，损失绝对增量默认最多 0.1，可用 --max-retention-drop 和 --max-loss-drift 覆盖。超限时停止，不发布退化权重。重启时沿用原配置和输出目录，流水线可从最近保存点继续。跨阶段固定能力集评测仍由版本 2 的 evaluations 和 capabilities_file 负责。

## 独立采样进程

默认在训练进程内采样。启用独立采样时，在受信任的共享目录启动一个或多个常驻进程，每个进程负责一个设备。例如在两个终端分别运行

```bash
.venv/bin/python -m scripts.rollout_worker --queue /mnt/shared/private-rollouts --device cuda:0
.venv/bin/python -m scripts.rollout_worker --queue /mnt/shared/private-rollouts --device cuda:1
```

在训练阶段 args 追加 `--rollout-queue=/mnt/shared/private-rollouts` 和 `--rollout-timeout=300`。共享目录必须支持原子重命名，仅限可信训练和采样进程读写。目录中临时包含权重和输入 Token。不要使用公开可写目录。所有进程需要兼容的模型代码、精度和注意力后端。可在 CPU 使用 --device cpu。工作进程持续轮询，手动停止或使用 --once 只处理一个请求。

训练进程在每个更新批次发布当前模型快照，异步提交采样请求并按提交顺序消费。--rollout-workers 控制每组并发，--prefetch-groups 控制并发组数。工作进程仅生成 Token，验证器和参考答案留在训练端。请求 ID 或快照版本不符、超时及异常响应都中止更新。快照不跨更新复用。--max-policy-lag 限制组内重复策略优化带来的最大更新差，默认 1，即最多两轮策略更新，设为 0 时仅允许一轮。

共享文件队列每个数据并行进程每次更新写入一份完整权重，适合验证与小规模实验。训练进程等待本批采样结束后才更新权重。当前未实现增量权重广播、跨更新流水化、崩溃任务自动迁移或多机吞吐保证。
