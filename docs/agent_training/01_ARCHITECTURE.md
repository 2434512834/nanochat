# 架构与版本边界

| 层次 | 输入与输出 | 负责事项 |
|---|---|---|
| 模型 | 用户题面、公开工具签名、已经发生的观察 → 一次 assistant 回复 | 选择工具、组织参数、检查证据、改计划、澄清、拒绝、结束。能否学会取决于训练和留出评测 |
| 运行时 | 一次 JSON 动作 → 真实成功或失败观察 | 校验、权限、预算、模拟状态、超时和轨迹事件。不会给模型补动作 |
| 训练 | 验证轨迹、动作偏好、交互任务 → 损失、梯度、优化器、检查点 | 决定哪些 token 参与训练，统计训练信号，绑定数据与随机状态 |
| 评测 | 独立的套题和执行模式 → 分子、分母、失败样本 | 区分可解性、脚本行为、模型自由生成、受约束生成、更新证据与冻结测试 |

## 实际路径

1. `scripts.agent_data` 调用 `data.agent_zh`。先分配场景，再选择公开工具菜单和隐藏状态。`verified_episode` 经 `Session.step` 回放，分叉时重放可见前缀。正确参考轨迹只用于生成数据、校验和独立回放。
2. `scripts.agent_pipeline` 编译原生 v1 阶段清单。`scripts.stage_pipeline` 负责按顺序加载父模型、检查跨阶段切分、调用训练进程、校验检查点并执行门槛。已有 `scripts.launch_text → scripts.sft_cycle.bind → scripts.training_cycle.train_direct → scripts.chat_sft → local_recipe.replay` 仍处理原本地 SFT 配方。训练数据集进入打包与已提交曝光统计，`--sft-local-recipe` 已有实际消费路径。本次 Agent 任务借用共用阶段训练器的监督交叉熵，支持直接接入任意原生父检查点。
3. `scripts.distill_train / scripts.chat_dpo / nanochat.agent.train → scripts.stage_train → encode_row / make_objective`。前两者分别监督完整轨迹和只评分叉动作。RLVR 经 `policy_update → sample_group → GPT.generate → Session.step → render_next_turn`，仅将已发生的真实反馈交给下一轮。按组取优势、计算策略损失、回传、裁剪、更新，最后调用 `checkpoint_manager.save_checkpoint`。
4. `scripts.agent_chat / scripts.agent_eval → ModelResponder → GPT.generate`。开启约束时改用同一模型的 logits 和对象语法；记录解码模式。默认不把脚本或参考轨迹作为失败回退。
5. 混合后的普通中文能力走 `scripts.zh_eval`。`eval.stage_metrics` 的领域命中率采用与训练相同的任务索引。

## 同题不同环境

`StageExample` 迭代时只提供原有的 `(ids, labels)` 序列。隐藏的 `info` 同步保存任务身份、样本、领域和统计。`bind_task` 用标准 JSON 与 SHA256 绑定可见前缀、标注、完整环境、难度、领域、来源身份。声明同一个样本 ID 却有不同任务定义时拒绝加载。磁盘缓存单独存储元数据，长度重排和去重保留身份。旧调用者手工提交的普通 tuple 仍可用原 prompt 键。

任务索引、参考答案、未来反馈、用户更正时间、模拟状态和内部调用 ID 不追加到模型输入。多线程预取保留提交次序，每个采样新建会话。已拟合奖励头按原题面隔离留出集，使用本次轨迹的可见前缀给成功提交附加可选评分。默认关闭。

## 兼容与范围

- v1 的计算器特殊符、仓库快照、代码和 SQL 受限入口不变。v2 仅开放白名单内存工具，无法访问宿主文件和真实业务服务。旧环境不套用新行为约束，跨协议评测分开报告。
- 新增课程和更新证据针对单进程、单设备、一次策略 epoch。原分布式路径保留。没有新增模型结构、注意力、KV 缓存或 CUDA 流实现。
- 进程中断后按已提交优化器边界恢复，模拟任务可按数据与采样状态重建。没有跨会话长期记忆，也没有对未知外部副作用的自动重试。
