# 训练异常分流与恢复接口

## 修改前记录

本地 main cd653c842443d208b06b96d3e91307753fcd1327 存在并行工作。保留未跟踪的 training_ops 及其他代码。WSL Linux 和项目声明的 Python >=3.10、Torch 2.9.1 留到后续验收。现有 BASE 的 GAP 事件包含 loss_spike_context，健康监控按间隔抓取梯度和损失。启用 training_ops 后，base_train、chat_sft、stage_train 安装 runtime.install_failure_recorder 写失败记录，部分 OOM 还提供保持全局批次的建议。已有 experiments.experiment 管理尝试次数。缺口是异常分类、跨次观测与样本处置记录，不确定数值异常出现频率和实际训练效果。

拟仅扩展 runtime.py 的 recovery 配置和失败钩子，新增同目录 incidents.py、runs/incident_policy.json、tests/test_training_incidents.py、本文。明确区分训练中断与离线样本处置。恢复交给 checkpoint_manager.find_last_step 的 resume 路径及原生入口。P0 风险包括跳过未记录、跨 rank 分歧、训练配置错配、误用仅权重快照和异常后继续更新。P1 风险包括异常日志泄露原文、磁盘空间不足、误将空分片计作整体无监督、跨奖励组对比和原始异常被记录异常覆盖。计划在后续 WSL 验收策略边界、复位与状态恢复、异常链、同任务来源、全局目标、原子失败、全 rank 门禁、完整检查点、OOM、精度与吞吐对照。本轮不执行验证。

## 启用边界

将 [incident_policy.json](../../runs/incident_policy.json) 的 recovery.incidents 节合并到已有 training_ops 配置。模板默认关闭。enabled 为真时，原有未捕获异常钩子将分类附在 failures 下按进程写入的 JSON 中，同时保留原有错误、栈和恢复提示。OOM 建议沿用 resources.oom_advice 的等全局批次候选，不访问故障设备，不重新运行当前更新。已中断的工作进程一律停止，restore_requested 仅提示启动器在下一次尝试前重新核验恢复点。异常文字分类是启发式的，原始错误仍须保留审阅。磁盘耗尽时本地日志也可能写不出，此时原钩子仍会报告原始异常。

rules 键可用 loss_spike、nan、inf、gradient、zero_supervision、flat_reward、oom、disk_full、checkpoint_write、checkpoint_read、data_read、environment、unknown。缺省动作 stop。每条规则用 action 选择 record、stop、skip、quarantine、restore。仅六种观测量可以指定大于 1 的 consecutive。该阈值按同一指标有观测的连续次数判断，初始为 1。未观测的指标保持计数，不填虚构的零。阈值不影响原有非有限值门禁和更新准入。

## 显式接口

训练循环以外的调用者可导入 nanochat.training_ops.incidents。下列操作均未自动安装到逐步训练路径。

1. 在单一汇总者创建 IncidentTracker(root, stage, run_id, policy, state=...)。policy 是已经启用的 recovery.incidents 对象。state_dict() 返回身份、递增的尝试号和各项计数，另行保存并按原参数恢复。不同配置、阶段或运行无法复用。需要保持原训练检查点格式时使用独立状态文件，并在同一次安全保存边界绑定。
2. observe(attempt, loss=..., gradient_norm=..., supervision=..., reward_counts=..., loss_spike=..., sample=...) 仅接收已经全局归约的主机标量。每个累积窗口的尝试号递增，重试使用新号。supervision 是有效目标总数。reward_counts 为有效奖励组数与其中存在组内奖励差异的组数，两者都只统计完整分组。没有组时不增加连续无差异计数。loss_spike 传入已有 BASE GAP 记录的 loss_spike_context 字典，正常采样传空字典，未观测时省略。保留至多八个打包引用。梯度范数非有限或不大于零均可触发告警，不能据此单独认定参数异常。
3. act(category, reason, sample=..., offline=True) 用于离线准入。仅 data_read、environment、zero_supervision、loss_spike 可配置跳过或隔离。调用者必须传入 sample_id、task、source_id。跳过决策先原子写入 incidents，隔离引用写到 quarantine，失败时不返回放行结果。调用者在生成新视图时据此排除记录，原始文件不动。训练中的此类决策一律转为 stop。observe 返回全部触发事件，调用者需在统一安全边界传播停止或恢复请求，禁止单一 rank 自行跳过。
4. 请求 restore 时需给出明确的 checkpoint_dir。resume_candidate 通过 checkpoint_manager.find_last_step 的 resume 模式查找最近结构有效的候选并绑定 stage_id、run_id，返回被拒绝的新版本和候选 ID。只接受带这两个身份的托管检查点，不替代原生入口对数据、模型、词表、优化器、调度、RNG 和所有 rank 的复核。没有自动加载、重启、移动或删除。
5. guard_batch_change(before, after) 比较 micro_batch、accumulation_steps、sequence_length、world_size 的积与 global_batch_tokens，并要求上下文、拓扑、objective_id、normalization、recipe_sha256 保持一致。调用方仍需绑定这些标识的真实内容并核对掩码、分组与实际全局分母。等全局批次也不保证逐位相同。

## 交付状态

IMPLEMENTED_UNVERIFIED。测试代码见 [test_training_incidents.py](../../tests/test_training_incidents.py)。未运行测试、训练、异常注入、恢复或性能对照。仅自动接入原有失败钩子，连续观测、离线排除、跨 rank 处置与恢复候选的实际应用留给显式调用者。
