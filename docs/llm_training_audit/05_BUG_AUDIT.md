# 已定位问题与风险

按独立根因去重。P0、P1 指可能影响正式结果的路径，反例成立不等于既有模型已经被污染。P2 含功能缺口，P3 含测试与性能。下表 10 项已有对应改动和定向回归，未计入已有角色、DSA 或 Muon 改动。新改动在开发中暴露的 3090 入口回归并入 B03，不重复计功。

|编号|级别|文件和位置|根因、触发与影响|改动、验证和状态|剩余风险|
|---|---|---|---|---|---|
|B01|P0|training_routes/pipeline_audit.reward_sources、scripts/training_cycle.run_cycle|V2 奖励拟合与选轮不在完整问题清单，旧头可沿用，可能泄漏或奖励错配|纳入守卫和 strict，核对源、文件与策略实际使用的摘要。test_lifecycle_budget 及真实导入头冲突 PASS|依赖外部提供方完整报告身份，未验证近义污染|
|B02|P0|scripts/chat_sft 保存元数据、training_cycle.train_direct|中断或完成后复用同名 SFT 时未确认原始晋级父 ID，可能接错模型|持久化父 ID 并追溯旧链，错父拒绝、wire3 重载 PASS|旧祖先已被裁剪则不能证明，必须停止|
|B03|P1|scripts/mid_train.require_budget、launch_text.main、training_cycle.run_cycle|新正式计划可无条件沿用七段各百步，覆盖没有保证|正式准入需显式预算，RTX 单独识别，test_launch_3090 和 lifecycle_budget PASS|无自动测量的推荐配额，示例不可直接放行|
|B04|P1|training_routes/exposure.supervision_report、scripts/stage_train 保存分支|仅回放也能满足旧总目标和长窗口。反例 4 个监督位、1 个整窗、主源 0|检查主源监督、整窗及实际行覆盖。test_lifecycle_budget 双进程和 test_stage_training 恢复 PASS|行覆盖不代表全文和知识掌握|
|B05|P2|scripts/stage_train.policy_budget、training_routes/budgets.compile_budgets|重采、复用与有效样本缺乏统一验收|新增可选轨迹门槛和持久计数，test_reward_system 的模拟采样及真实恒奖拒绝 PASS|非恒奖仍不保证每条梯度有效|
|B06|P2|scripts/reward_train.fit、rlvr_train.learned_score|只有验证损失和精度难看出置信度偏差，空过程列表可触发空栈|增加 Brier/ECE 与空列表处理，解析样例、真实四条验证 PASS|选轮集不能证明域外校准|
|B07|P2|eval/faithfulness_review.prepare 与 summarize|开放回答缺少可核对匿名语义差错统计|同协议盲审、不可修改答卷正文、按维度分母。test_lifecycle_review PASS|未收集真人标注|
|B08|P3|nanochat/update_diagnostics.summarize_update_probe|逐组两次同步读取标量|分设备合并回传，test_update_diagnostics 与 bench_update_probe PASS|仅局部基准|
|B09|P3|tests/test_gpu_profiles.test_profile_graph_and_gradients|A800 默认关闭图，测试却强求开启|图测试显式开启，另测默认仍关，原精度和回放断言不变，96 项复测 PASS|其他卡未实测|
|B10|P3|tests/test_prepare_exact_view.test_cli_plan_gates_and_unchanged_data|CLI 用例依赖未随仓库提供的 data/mid/base.jsonl|抽出 tests/mid_fixture 供两个测试共用，保留七段别名和全部隔离校验，148 项复测 PASS|生产数据仍需独立准备|

## 九类永久风险

|领域|回归证据与未覆盖项|状态|
|---|---|---|
|CUDA 异步生命周期|显式图捕获和重放测试已过，长时并发、异步释放压力未重测|PARTIAL|
|数值稳定|小形状 FP64、FP32、BF16 与非有限异常，真实 D32 未重跑|PARTIAL|
|训练正确性|13 个检查点，恒奖正确拒绝，端到端策略学习未成功|PARTIAL|
|生成与边界|复制含结束位，长外推失败|FAIL|
|KV 与推理|重载和 greedy 已验，跨后端与超长服务未验|PARTIAL|
|状态与数据|4 对 2+2、恢复故障、错父、摘要变更|PARTIAL|
|数据与词表|从零小词表、分片视图和输入隔离，正式语料未验|PARTIAL|
|分布式优化器|Gloo 双进程覆盖，跨机、异构和变卡未验|PARTIAL|
|性能与维护|局部同步优化，默认 FA3 和代码沙箱缺依赖|BLOCKED|

## 仍开放

O01 P0，代码奖励和仓库任务沿沙箱路径需要 /usr/bin/bwrap，实例缺依赖且用户命名空间操作被拒。11 个失败用例见 [回归](../../实验报告/专项测试/20_REGRESSION_RESULTS.md)。在具备隔离能力的 Linux 重跑，不降级为裸执行。O02 P0，D32 显存与恢复见 [性能](../../实验报告/专项测试/21_PERFORMANCE.md)。O03 P1，固定长度复制迁移 FAIL，按 [路线](22_IMPLEMENTATION_ROADMAP.md) 测混合长度和重复模式。O04 P1，未获得真实有效策略轨迹。O05 P2，默认 FA3 离线内核未安装，显式 SDPA 只验证另一条路径。开放项不计入修复数。
