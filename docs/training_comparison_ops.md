# 历史实验描述统计

状态为 IMPLEMENTED、NOT VERIFIED。比较由
`nanochat.training_ops.comparison.compare(records)` 生成。记录按输入顺序分组，
首个有效组作为基线。结果只描述观测差异，未经验证的模型能力和速度不作排名。

## 在 WSL 使用

将 `INDEX` 设置为本地实验索引的实际路径。以下命令尚未执行。

```bash
python -m scripts.training_ops compare "$INDEX"
python -m scripts.training_ops compare "$INDEX" --run-id "$RUN_A" "$RUN_B"
python -m pytest tests/test_training_comparison_ops.py
```

针对单因素、配对种子和预注册晋级门槛，继续使用
`python -m scripts.experiment_compare --help` 中的专用入口。

## 记录契约

| 内容 | 字段和口径 |
|---|---|
| 身份 | 训练记录要求 `run_id`。保留 `attempt_id` 和 `stage`，完成状态接受 `complete`、`completed`。 |
| 训练条件 | `configuration`、`hyperparameters` 用于区分规模、架构、Attention 后端、优化器、LR、Batch、数据配比、精度和策略。随机种子另填 `random_seed`。 |
| 初始状态 | `initial_model`、`parent_checkpoint_id` 或 `source_checkpoint.checkpoint_id`。若恢复时只能确定中途检查点，比较会受限。 |
| 数据 | `dataset_version` 和 `tokenizer_version` 需包含 SHA256。优先传完整明细。实际训练量用 `input_tokens` 和 `supervised_tokens`，后者仅计成功更新。 |
| 评测控制 | `budget`、`protocol`、`sampling`、`hardware` 传入冻结配置和实际设备。未知值留空。 |
| 指标 | `metrics` 是扁平字典。相同字段必须使用相同定义和单位。可覆盖训练及验证损失、BPB、Nats/Token、困惑度、各类准确率、保真度、泛化、重复率、EOS 率、吞吐和有效吞吐、显存峰值、耗时、GPU 小时和检查点字节数。 |
| 外部评测 | 填 `measurement_kind=inference`、`checkpoint_id` 或 `model_id`。逐题记录填 `question_id` 或 `case_id`。必须保证同题同 ID。整体重测不填题目 ID。 |

索引中的 `decision-` 评测不论晋级或被拒绝，都按推理结果单独统计。
预算账本可能包含中断后保留的预留量，`budget_consumed.*` 只反映预算消耗，
不会填充成功更新的 Token 数。外部评测和其他 Codex 的能力结果仍为 PENDING INTEGRATION。
夹具须明确标记 `fixture=true` 或 `is_fixture=true`，比较时排除。
同一训练阶段和 Run 出现多个完成尝试时全部标记冲突，避免猜测有效版本。
缺失关键信息的训练记录单独展示，不参与跨种子估计。

## 统计口径和局限

1. 同设备、同配置、同控制条件的训练先按种子聚合，同种子多次运行取均值。
   完整且至少有三个独立种子的指标才给出均值的 95% 自举区间。
   自举复用现有函数，使用局部固定种子和 2000 次重采样。种子独立性依赖
   实验设计与来源声明，报告无法从数字本身证明独立。
2. 同一模型的整套重复推理只贡献一个模型均值。逐题测量先按题取均值，
   再让每个不同题目等权。推理记录不提供跨训练种子的置信区间。
   题集指纹不同、设备不同和部分指标缺失均产生限制说明。
3. `cohorts` 给出原始测量数和有效统计单元数。标准差采用样本标准差，
   变异系数以均值绝对值为分母。样本不足或均值为零时相应字段为 null。
   P50、P90、P95 取最近秩，偶数样本的中位数取中间两数的算术平均。
4. `comparisons` 给出控制差异、配置变动及每项指标的有符号差值
   `candidate - baseline`。相对变化为差值除以基线绝对值，零基线返回 null。
   `limits` 说明可比性限制，`excluded` 记录无效输入序号和排除原因。

后续应使用真实完成记录、重试和中断记录、不同设备、相同问题重复推理及
跨版本评测协议检查索引到报告的完整调用链。开发测试中的数字均为夹具。
