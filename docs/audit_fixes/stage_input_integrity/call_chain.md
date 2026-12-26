# 调用链与改动清单

行号使用写回后版本。下表列全 18 个改动的源码文件。另新增 `tests/test_stage_input_integrity.py`。未修改既有测试文件。

| 文件及行号 | 函数及作用 |
|---|---|
| nanochat/training_routes/admission.py:23–45 | read_jsonl_snapshot 逐行处理原始快照。parse_training_json 复用重复键和有限数检查，parse_training_row 保留对象约束 |
| scripts/stage_train.py:64–83,193–205,309–325,386,400,689,704–736 | sampling_schedule 校验列表与阶段字段。train_stage 统一调度和载入失败传播，普通 RLVR 先汇总无效标记 |
| nanochat/training_routes/decay.py:4–8 | check_stage_lr 检查整个计划的 FP32 上下界 |
| nanochat/training_routes/continual.py:19–33,84–115 | files、_domain_files 和 Continual.__init__ 使用严格解码，同一次初始化复用解析出的配置 |
| nanochat/training_routes/joint.py:7–8,30–36,75–82 | JointControl.__init__ 校验任务配置，复用 InvalidReward，shape 保留已有防线 |
| nanochat/training_routes/policy.py:105–162 | policy_update 内 collect 捕获无效奖励，所有进程进入已有错误汇总 |
| nanochat/rollout/__init__.py:13,67–87,124–126 | InvalidReward 和 sample_group 的 finish 在裁剪前检查原始验证值与加分 |
| scripts/reward_train.py:115–127 | load_head 在传输至目标设备前校验来源、类型、一维 FP32 权重、宽度及有限性和标量偏置 |
| scripts/rlvr_train.py:11–41 | learned_score 在最小值归约前标记异常 logit，rollout 统一异常类型 |
| scripts/online_pair.py:10–32 | sample_reply 在候选排序前拒绝非有限内积 |
| scripts/reasoning_search.py:12–45 | _reward_scorer 传入模型宽度，复用加载检查，保留搜索独有检查 |
| scripts/post_train.py:27–33,84–119,202–205,227 | read_rows 保留物理行号和字节指纹，run 统一余弦调度及重试预检 |
| scripts/qwen4_teacher.py:89–115,141–149 | check_pack 与 produce 使用同一物理行读取器 |
| scripts/stage_pipeline.py:26–27,120–125,149–154 | read_manifest、verify_teachers、run_pipeline 严格解析清单、持续配置和能力配置 |
| scripts/mid_train.py:81–91 | main 对输入配方和已存计划使用相同解析器 |
| scripts/training_cycle.py:30–34,186–211 | validate、run_cycle 严格解析外部策略、MID 配方和恢复计划 |
| scripts/qwen4_official_parity_gate.py:16–19,119 | assess_gate 复用 qwen4_parity_fingerprints.sha256_file |
| scripts/chat_rl.py:354,517 | 保留实际数据指纹调用，移除旧的 cached_gsm8k_fingerprint 定义 |

## 正常路径和失败边界

- 阶段计划进入 stage_pipeline 或 training_cycle，MID 配方经 mid_train.compile_plan 展开。独立 CPT、蒸馏、DPO、RLVR 使用 stage_train.main → train_stage。权重计划先经 sampling_schedule → checked_weight_total，再由采样器选任务。拒绝发生在训练循环之前。未修改输入记录、已有隔离选项或晋升阈值。
- 阶段预热和衰减使用同一个 step_lr 计算预检与运行值。持续学习按 decay 的 retries 次方检查最坏情形。普通阶段经同步和裁剪后才到 stage_train.py:799 的 optimizer.step。高级策略由 policy.py 的内部更新路径执行。最终阶段写出点在 stage_train.py:833。旧 post_train.run 有单独的余弦路径，同样在循环前拒绝异常。
- 奖励头由 reward_train.fit/main 生成。RLVR 从 load_head → learned_score → sample_group → 普通 rollout 或高级 policy_update。普通路径用现有 totals 同步异常位并清理梯度，高级路径在已有汇总处失败。加载错误由 nanochat/dataloader.py:65 的分布式错误函数同步。单卡在线偏好训练经 online_pair.sample_reply 排序。搜索经 reasoning_search._reward_scorer。有效奖励公式、模型结构和检查点格式保持原样。
- 共享 JSONL 入口还被 reward_train.py:141–142、kd_generate.py:109 和 review_zh.py:92 调用。教师源数据使用原始字节计算哈希并解析。未逐一对每个消费方注入所有异常。
- 在异常入口验证无更新、无新发布。已有 test_stage_training.py:240 验证失败门禁阻止流水线推进。未将每种故障都注入完整的候选晋升流程，不能将两者合并宣称为逐例端到端证明。
