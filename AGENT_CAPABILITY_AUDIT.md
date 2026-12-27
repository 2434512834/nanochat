# Phase-12 纯文字模型 Agent 训练审计

基线 main / 969605f505095606950f5ed4fa35be52d92606be。开始时 git status --short 有 1,063 行，含用户删除的旧审计文档、已有代码修改和未跟踪文件。旧文档从 HEAD 读取，当前实现以工作树为准。WSL 首轮 Agent、Joint 测试 142 通过。

## 调用链

- 数据经 scripts.agent_data → data.agent_zh.generation → scenes → views → publish。先分场景，再生成视图。模型只接收 public_prompt 和已完成的交互。
- scripts.agent_pipeline 编译各阶段。chat_sft 本地混合配方通过 recipe_sources._agent 重放，render_agent 使用原生协议。轻量冷启动则通过 distill_train → stage_train → encode_row 训练，无需外部教师。
- agent_train → nanochat.agent.train → stage_train(rlvr) → policy_update → stream_groups → sample_group → GPT.generate → Session → runtime → simulation / tools → behavior → group_advantages → 反传与发布。候选按独立环境执行。
- training_cycle 将 Joint 和 Agent 映射到两次独立的 RLVR 调用。JointControl 控制分域采样、奖励尺度、KL 和约束。现有 formal_joint_schedule 只包含 train、science、logic、evidence，不能宣称已在九类任务上联合训练。
- 评测使用 scripts.agent_eval 和 scripts.zh_eval。普通 SFT、推理、Tokenizer、注意力数学、BASE 目标和优化器公式保持原状。

## 主要发现与验收计划

种子 42、每组两个候选时，旧串行首组为 478163327、107420369，预取为 561818252、660263585。旧预取每组额外抽取 64 位随机数，后续任务采样也随之改变。修复在新训练记录版本，旧预取断点延续历史算法。正式配方继续关闭。验收比较同设备同配方生成、掩码、梯度、断点状态和已提交顺序。

九类风险对应检查如下。CUDA 异步与生命周期检查队列关闭、同设备精确对照。数值与非有限值检查奖励及梯度。训练语义检查动作掩码和无信号更新。采样检查预算和停止。KV 与推理复用现有 GPT，不改变缓存算法。Checkpoint 检查跨进程恢复。数据检查跨视图身份及测试隔离。分布式保留统一错误归约，未执行多卡实机验证。性能检查记录测量范围及默认开关。新增风险包括持久日志体积、不同设备采样差异和评测误用。

详见 [验收矩阵](AGENT_TRAINING_ACCEPTANCE.md) 和 [平台边界](AGENT_PLATFORM_REMOVAL.md)。
