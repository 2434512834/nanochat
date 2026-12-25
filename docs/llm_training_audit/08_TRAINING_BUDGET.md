# 预算和计数口径

从 runs/formal_cycle.json、mid_training.json、formal_joint_schedule.json 和 launch_text 的 A800 无教师计划核对。均为计划值，未启动正式运行。

|阶段|未覆盖时的工作量|不可直接推断|
|---|---|---|
|BASE|131072 × 262144 = 34359738368 输入位，2048 长度时全局 128 条序列|屏蔽、溢出重试、重复文档后的净监督量|
|Indexer|32 步|保留的注意力质量|
|MID|单进程单窗口累积 1，700 窗口，100 × (1024 + 4 × 2048 + 2 × 4096) = 1740800 输入上限|主数据和回放各自有效量|
|SFT|500 × 262144 = 131072000 输入位|用户和系统消息不贡献回复 CE|
|冷启动|100 步|轨迹质量与难度跨度|
|联合策略|500 轮 × 累积 4 × 组 8 = 16000 初始轨迹。每组最多再试 2 次。每轮 2 次策略更新，全部完成时 1000 次|不能把采样数、非恒奖组轨迹数、复用数相加|
|Agent|20 × 4 = 80 初始轨迹，回复 192，整段 1536|环境返回不算动作监督|
|自我提升|最多 3 轮，每轮 10 步，搜索预算 1536|没有合格修订可以是 0 步|

## 本次行为改变

scripts.launch_text --stage-budgets 通过 nanochat/training_routes/budgets.compile_budgets 编译到已有 stages。BASE/SFT 可指定全局批与精确输入量，不能与 updates 并用或向下取整。冷启动、蒸馏和偏好支持更新与累积。策略 initial_trajectories 必须被进程数 × 累积 × 组大小整除，min_active_trajectories 是有效组轨迹下限。策略阶段 steps 代表外层轮数。未定义阶段、重复目标和不合法数值拒绝。--dry-run 只解析预算，须检查 mid_budget_error，退出零不等于数据与设备合格。

新建严格正式 MID 要求显式七段监督、主任务和文档覆盖下限。RTX 冒烟与已冻结的旧计划保留兼容。独立旧 MID 的三字段格式仍可使用。示例均为语法演示，其规模未按用户语料定标。升规模应先用抽样的每窗口有效目标分布及主任务概率估算保守下界，取算力上限内能满足覆盖、独立验证、回放保持的计划。若不可同时满足则拒绝并重拟。不同深度不应套用示例常数。scripts/training_plan、scaling_law 可辅助拟合，未实现全阶段自动预算优化。

## 观测边界

- CPT 预算的 planned_tokens 是监督下限，consumed_tokens 是成功窗口输入，supervised_tokens 排除 -100，masked_tokens 取差。当前更新失败即中止，optimizer_update_tokens 等于已提交监督量，successful_updates 为提交编号，skipped_updates 为 0，effective_batch_tokens 为累计监督量除成功次数。不能推导每个标签都产生非零梯度。
- fair 路线每个进程以 r + world × i 取同一置换，按各来源全局序列数重建已提交前缀。物理 JSONL 行累计窗口末端定义文档。unique_documents 计触达行，repeated_documents 为访问窗口数减触达行数，含同文不同窗口。另报 repeated_windows、window_epochs、dataset_coverage。覆盖不等于全文训练完，也不等于语义去重。跨进程 1/2/4 排列对照和真实双进程 CPT 已验。
- 读盘、预取、编码、前向、反向与更新是不同事件。本次只给已成功更新的 CPT 增强来源归约，没有给所有入口实现逐事件账本、全局唯一语义样本、以 Epoch 或实测 FLOPs 驱动的停止器。BASE 模型估算 FLOPs/token 不能替代硬件计数器。
