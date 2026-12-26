# 多领域持续学习与退化控制

在 WSL 的项目根目录执行。该功能默认关闭。启用时每次优化器更新都检查受保护领域，面向小型、固定且经过审核的开发集。

## 使用

在 Base、SFT、CPT、蒸馏、DPO、RLVR、Agent、GSM8K RL、旧版 post_train 或 DSA 索引器训练命令后追加 `--continual-config runs/continual/policy.json`。例如从已有模型做 CPT 时使用

```bash
.venv/bin/python -m scripts.cpt_train \
  --source-dir checkpoints/base --source-step 10000 \
  --train data/mid/math.jsonl --validation data/mid/math_val.jsonl \
  --steps 100 --save-every 10 --output-dir out/math-continual \
  --continual-config runs/continual/policy.json
```

版本 1 和版本 2 的 stage_pipeline 清单支持顶层 `"continual_config": "runs/continual/policy.json"`。中训与自我提升配置也支持这个字段。冷启动独立运行时将命令行参数放入阶段 args。完整流程建议在顶层统一指定，确保中间阶段保留连续记录。分词器与外部奖励头不更新语言模型，不参与回放。

## 数据与可比性

- 策略文件内的 train 和 validation 路径相对策略文件解析。每行使用 `{"text":"文档"}` 或 `{"prompt":"问题","response":"参考答案"}`。每行必须能放入模型上下文，蒸馏样本还要适配教师的上下文。
- 样例只有中文、数学、代码、逻辑各两条训练题和两条验证题，用来检查流程。正式训练需要替换为足量且具有代表性的独立数据。两道题的准确率一次就会变化 50 个百分点，无法估计 2 个百分点的退化。
- 开发集用于控制回放与回退，不能充当最终封存测试集。程序检查回放训练与验证之间的规范化文本、问题和来源 ID 重叠。原生阶段与正式流水线还会交叉检查阶段 JSONL。独立 Base、SFT 的原始语料、语义改写和外部教师的训练数据仍需另外审计。
- 验证准确率按整条样本的全部受监督 Token 在给定前缀下是否都为首选计算。对问答只统计回复和结束标记。验证损失为受监督 Token 平均交叉熵。这两项是局部保持指标，不等于代码执行通过率或开放问答基准成绩。需要后者时保留原有独立评测门槛。

## 回放与蒸馏

每次更新从一个领域取一条经验。weight 是相对领域权重，接近退化边界时采样权重最多增加到原来的四倍。min_ratio 与 max_ratio 限制回放梯度的混合系数，不是主数据流中回放 Token 的占比。

```text
总梯度 = (1-r) × 主任务梯度 + r × 保持梯度
保持损失 = (1-k) × 旧样本交叉熵 + k × T² × KL(旧模型分布 || 当前模型分布)
```

k 为 kd_weight，T 为 temperature。教师默认为 source，冻结该阶段开始前的模型。首次从零开始的 Base 没有旧模型，仅使用回放交叉熵。也可指定 `"teacher":{"dir":"checkpoints/old","step":1000}`，要求分词器一致。索引器只更新索引参数，回放使用原有稠密注意力教师的 KL。联合 RL 的多轮策略更新也逐次检查。

## 退化与恢复

每个领域分别维护历史最高准确率和最低损失。max_drop 是准确率绝对下降上限，例如 0.03 表示 3 个百分点。max_loss_increase 是交叉熵上升上限。任何一个领域越界即拒绝本次更新，其他领域提高不能抵消退化。

越界后在内存中恢复本次更新之前的权重、优化器、梯度和路由计数，以 retry_factor 缩小学习率，使用同一组混合梯度重试。默认最多重试两次。重试成功时下一次回放混合系数升至上限。重试耗尽时停止，不发布未通过的模型。进程崩溃或设备故障仍依赖磁盘断点。继续训练须保留原始策略、文件、教师和训练参数。

checkpoint 的 meta_*.json 内 continual.best 记录分领域最佳值、阶段和更新编号，continual.history 记录每阶段起止指标，continual.recoveries 统计本阶段成功恢复时的重试次数。各项峰值可能来自不同模型，记录不保证存在同时达到全部峰值的单个 checkpoint。

启用此模式会增加冻结教师的显存、每次更新的验证开销以及主机内存中的临时回滚快照。先小规模测量资源用量，再决定是否扩大训练规模。
