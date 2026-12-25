# 可选训练健康监控

状态为 IMPLEMENTED、NOT VERIFIED。仅当入口显式启用健康监控时构造
`nanochat.training_ops.health.TrainingHealth`。下例是传给构造函数的 JSON 对象。
阈值仅用于开发，尚未标定。

```json
{
  "enabled": true,
  "monitor_interval": 100,
  "sample_layers": [0, 1],
  "sample_tokens": 16,
  "sample_heads": 2,
  "sample_values": 1024,
  "activation_monitor": false,
  "diagnostic_mode": false,
  "record_histogram": false,
  "window": 20,
  "alpha": 0.2,
  "sigma": 6,
  "consecutive": 2,
  "cooldown": 200,
  "limits": {
    "loss": {"max": 20, "level": "ERROR", "action": "diagnose"},
    "gradient_norm": {"min": 1e-10, "level": "WARNING", "action": "warn"}
  },
  "min_delta": 0.001,
  "plateau_patience": 3,
  "plateau_decay": 0.5,
  "min_lr_factor": 0.125,
  "auto_lr": false,
  "minimum_scores": {"assistant_end_accuracy": 0.9},
  "protected_skills": ["task_accuracy.copy"],
  "max_domain_drop": 0.03,
  "stop_on_regression": false
}
```

## 如何读数据

- 每次尝试调用 `begin(step + 1)`。重试丢弃上一次采样。前向用
  `with health.forward()`，只在命中间隔的首个微批装载临时钩子。
  完成 unscale 后调用 `before_step()`。只有成功更新才能调用
  `commit(new_step, loss, step_seconds=dt, valid_targets=targets)`。
  空监督窗口、预取和溢出失败不进入成功更新统计。
- 报告 `sample` 是记录进程的局部观测。参数按层选择，默认首尾层，
  每个张量按固定步距最多取 `sample_values` 个元素。更新比例为
  `||after - before|| / (||before|| + 1e-12)`。零初值用
  `zero_initial_sample` 标明，优先看绝对变化。未观测到变化可能来自
  局部梯度抵消、稀疏行未入样、舍入或冻结。优化器提供的
  `metrics.gradient_norm` 是全局归约后裁剪前的值，局部梯度在
  `before_step()` 采集。多 Rank 模式聚合运行指标和配置阈值关注的样本。
- 默认不启用激活采集。显式开启 `activation_monitor` 需要 eager 前向。
  配置 `token_groups` 可按当前词表填写高频、低频和特殊 Token ID 列表，
  例如 `{"frequent":[2,3],"rare":[6,8],"special":[1]}`。分组由调用者提供。
  `unchanged_fraction` 只表示本次采样的指定行未变化，无法据此认定某行从未受训。
- `diagnostic_mode` 需要启用激活采集。诊断对首行前缀最后一个 Query 做
  独立投影和掩码重建，最多采 128 个位置，按 GQA 映射选择 Key。
  报告是丢弃前的局部参考分布。DSA 使用原选择器计算前缀候选覆盖。
  MLA 采集潜向量。GDN、KDA 采集原始 QKV 投影、遗忘和更新率投影以及门控，
  注意力熵标记 NOT APPLICABLE。共享稀疏选择器、QSA、特殊投影和
  无法还原的掩码标记 NOT VERIFIED。监控不替换 Attention 后端。
  MoE 的比例反映首批抽样路由，完整负荷仍由现有 `finish_routing` 提供。
  当前无容量截断时容量利用率不适用。分块 LM Head 仅记录第一次投影。
- `metrics` 包括近期损失、梯度、更新、内存和可选磁盘指标。
  `checkpoint_dir` 指向已存在的持久化目录时采集该目录剩余字节数。
  `fetch_seconds`、`compute_seconds` 可传入实测数据等待和计算时间。
  使用已有 `layer_monitor.observe` 计算指数移动平均和突增，
  同时记录滑窗中位数、标准差和 MAD。告警级别支持 INFO、WARNING、
  ERROR、CRITICAL。动作 `record` 记录，`warn` 同时写日志，
  `diagnose` 附带历史，`stop` 或 `wait` 在下次安全边界停止并等待人工处理。
  跨 Rank 采样、检查点保护和事件写入必须以相同顺序调用。
- `checkpoint_guard()` 在所有 Rank 检查模型和优化器全量有限性，任一分片失败
  均拒绝发布。若统一保存策略已调用 `require_finite_state`，只需在保存时
  收集 `state_dict()`。恢复要求 `monitor_state`、配置、步数、协议和摘要一致。
  异常时保留最近健康版本。人工显式恢复后保留停止历史并允许下一次尝试。

## 验证指标与优化建议

仅接收开发集或验证集。SFT 沿用入口产生的 `qualification.accepted`，
同一步只计算一次，最终评测不推进耐心计数。只有绑定同一词表、验证数据、
掩码、损失、统计分母、监督区域和评测协议时，才计算验证 `target_ce`
与最近一次成功训练窗口的每目标交叉熵之差。没有协议时不输出差值。
训练的加权目标和 BPB 独立记录。

能力评测提供 `task_accuracy`、`domain_accuracy` 字典以及 `eos_rate`、
`repetition`、`generalization`、`unseen_accuracy` 等 [0,1] 分数。
调用 `validation(step, metrics, final=...)` 前将同一步且同协议的分数合并。
缺失受保护技能会阻止晋级建议。相对历史最好成绩报告绝对变化和受保护技能
保持率，基线为零时不计算保持率。真实能力评测联调为 PENDING INTEGRATION。
晋级候选供人工审查，保留原有早停、最佳检查点和正式验收逻辑。

默认只建议调整。显式 `auto_lr` 与正的 `plateau_patience` 同时启用后，
合格的验证 BPB 连续未改善达到耐心次数时缩小公共乘数，受 `min_lr_factor`
限制。下一次更新将原有调度器计算的 `lrm` 乘以 `health.lr_factor` 一次，
再使用已有 `scaled_lr`，保留参数组峰值、Muon 动量和权重衰减策略。
微批候选及显存预算由资源管理模块提供。运行中不自动改变微批和数据配方。

## 后续验收

WSL 中的定向命令如下，本轮未执行。

```bash
python -m pytest tests/test_training_health_ops.py
```

还需在相同随机种子与输入下对照 BASE、SFT 开关两条真实链路，比较
4 步与 2+2 步、梯度和参数、吞吐及峰值显存。另测混合精度重试、
双卡 NCCL、损坏状态发布拒绝、信号停止和诊断开销。CPU Gloo 用例仅覆盖
跨进程错误传播。未经验证前不建议在正式训练启用自动调参。
