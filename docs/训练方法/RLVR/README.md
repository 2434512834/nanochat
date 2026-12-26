# RLVR：一级训练模块

RLVR 是独立训练阶段，入口为 `python -m scripts.rlvr_train`；编排入口是 `scripts.stage_pipeline` 中的 `mode: rlvr`。本页按职责管理 RLVR，不改变当前 Python 包结构、命令行参数或训练语义。`scripts.chat_rl` 是 GSM8K 在线训练入口，`agent_rlvr` 是 Agent 场景；讨论它们时应标明入口，不将实现差异抹平。

## 子模块与代码归属

| RLVR 子模块 | 责任边界 | 当前主要实现或入口 |
| --- | --- | --- |
| Rollout | 按当前策略采样轨迹、组并发、预算与重试；P1-04 分组预取归此处 | `nanochat/rollout/__init__.py` 的 `sample_group`、`stream_groups`；`nanochat/training_routes/policy.py` 的 `policy_update`；`scripts/stage_train.py` |
| Reward | 将轨迹转换为奖励，包含可选的学习型奖励和长度惩罚 | `nanochat/rollout/__init__.py`、`scripts/rlvr_train.py` 的 `learned_score`、`nanochat/training_routes/policy.py` 的 `overlong_penalty` |
| Verifier | 检查答案或环境结果，并保留原始验证命中统计 | `nanochat/rollout/__init__.py` 的 `verify`、`nanochat/rewards/` |
| Advantage Estimation | 组内中心化、GRPO 标准化、RLOO 留一基线、PPO 的 GAE | `nanochat/training_routes/advantages.py` |
| Policy Optimization | 当前策略目标、比率裁剪、GSPO 序列比率、DAPO 非对称裁剪与归一化、PPO 目标 | `nanochat/training_routes/policy.py` 的 `clipped`、`policy_update`；简单单轮路径在 `scripts/rlvr_train.py` 的 `backward_group` |
| Old Policy Log Probability | 对采样动作计算并固定旧策略概率，供轨迹复用时计算比率 | `nanochat/training_routes/policy.py` 的 `token_logps`、`policy_update` |
| Reference Policy Log Probability | 对相同动作计算冻结参考策略概率 | `nanochat/training_routes/policy.py` 的 `token_logps`、`policy_update` |
| KL Control | 计算参考 KL、设置或调整系数；联合任务按任务调整 | `nanochat/training_routes/policy.py` 的 `bounded_delta`、`adapt`、`policy_update`；`nanochat/training_routes/joint.py` |
| Gradient Update | 反向、有效动作分母、跨 rank 梯度同步、裁剪和优化器步进 | `scripts/rlvr_train.py` 的 `backward_group`；`nanochat/training_routes/policy.py` 的 `policy_update`；`scripts/stage_train.py` |
| Evaluation | 独立验证集的验证通过率和训练诊断 | `scripts/stage_train.py`、`nanochat/agent/evaluation.py` |
| Checkpoint / Resume | 保存模型及训练状态，恢复时检查配置和来源契约 | `scripts/stage_train.py`、`nanochat/checkpoint_manager.py`、`nanochat/training_routes/recompute.py` |

这些是职责边界，不代表每项已有独立 Python 文件。`policy_update` 同时协调多个子模块；表中的归属按数据流中的实际操作划分。

## 讨论与变更的归类

| 主题 | 主归属 | 相邻影响 |
| --- | --- | --- |
| P1-04 分组预取、`--prefetch-groups` | Rollout | 可能影响 Reward、Verifier 的执行并发和采样结果顺序；GPU 传输预取另属 Gradient Update 的数据供应路径 |
| GRPO、RLOO | Advantage Estimation | 优势进入 Policy Optimization 和 Gradient Update |
| DAPO | Policy Optimization | 动态组重试属 Rollout；超长惩罚属 Reward；组优势属 Advantage Estimation |
| Policy Update、多轮轨迹复用 | Policy Optimization | 同时检查 Old Policy Log Probability、Reference Policy Log Probability、KL Control、Gradient Update |
| 动作位置选择、分块投影、GPU 预取 | 对应概率计算或 Gradient Update 的性能实现 | 不作为算法或新训练阶段；需单独验证数值、梯度、同步、显存和吞吐 |

当前仓库没有找到将“P1-04”编号与分组预取绑定的定义；上表按用户给出的主题名称归类，不声称该编号已在代码中登记。

## 调用链与验收边界

`scripts.rlvr_train` → `scripts.stage_train.main("rlvr")` → 轨迹采样与验证 → 奖励和优势 → 旧策略及参考策略动作概率（适用时）→ 当前策略目标与 KL → 反向、同步及优化器更新 → 验证 → 检查点发布和恢复。具体参数与算法行为见 [RLVR 策略更新](../rlvr_policy_algorithms.md)。

修改 Rollout 或预取时，至少核对组顺序、随机状态、重试预算、空组、无奖励差异、并发结束和中断恢复。修改算法或概率路径时，核对动作掩码、温度、新旧及参考策略对齐、Loss、梯度、真实参数更新、非有限值和多 rank 归约。修改检查点路径时，核对模型、优化器、调度器、RNG 和恢复配置。性能改动还需在相同条件下测量 GPU 时间、峰值显存和有效 Token/s。未执行的验收应明确标为未验证。
