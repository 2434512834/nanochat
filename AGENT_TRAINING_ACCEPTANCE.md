# Phase-12 验收矩阵

验收列限定于表内的工程行为。ENGINEERING_PASS 表示对应数据、验证或训练路径有通过证据。所有 60 项均未取得模型 CAPABILITY_PASS。未验证合格教师正例、未见工具与组合的有效自主完成、普通能力保持，保守标为 NOT_VERIFIED。独立交互实测 0/30。不能据此批准正式训练或对外发布能力结论。

入口均省略 python -m scripts. 前缀。数据入口使用 zh-v3。家族测试证明样本能回放，不能证明模型执行。测试名位于 tests/test_agent*.py 和 tests/test_joint_control.py。产物相对证据包根目录。评测命令、训练命令分别见 [评测](AGENT_CAPABILITY_EVALUATION.md) 和 [训练](AGENT_TRAINING_IMPLEMENTATION.md)。

| 编号 | 能力 | 修改前 | 修改后 | 训练入口 | 测试证据 | 验收状态 |
|---|---|---|---|---|---|---|
|AG01|意图识别|已有 direct|直接请求与执行请求分流|agent_data → agent_pipeline|test_reference_families[direct]|ENGINEERING_PASS|
|AG02|工具调用判断|已有 clarification|信息缺失时先问|agent_data → agent_pipeline|test_reference_families[clarification]|ENGINEERING_PASS|
|AG03|无工具直接回答|已有 direct|禁用调用并核对回答|agent_data → agent_pipeline|test_reference_families[direct]|ENGINEERING_PASS|
|AG04|工具选择|缺少该场景|按别名选择查单工具|agent_data → agent_pipeline|test_extended_views[renamed]|ENGINEERING_PASS|
|AG05|工具描述理解|缺少该场景|轮换物流描述|agent_data → agent_pipeline|test_extended_views[renamed]|ENGINEERING_PASS|
|AG06|Function Calling|已有 order|查单动作回放|agent_data → agent_pipeline|test_reference_families[order]|ENGINEERING_PASS|
|AG07|JSON 输出|缺少该场景|原生和约束分列|agent_data → agent_pipeline|test_extended_views[renamed]|ENGINEERING_PASS|
|AG08|Schema 遵循|缺少该场景|校验别名字段|agent_data → agent_pipeline|test_extended_views[renamed]|ENGINEERING_PASS|
|AG09|参数提取|缺少该场景|抽取订单号到新字段|agent_data → agent_pipeline|test_extended_views[renamed]|ENGINEERING_PASS|
|AG10|参数类型识别|已有 math|计算器数值实参|agent_data → agent_pipeline|test_reference_families[math]|ENGINEERING_PASS|
|AG11|必填参数检查|已有 clarification|缺字段禁止试查|agent_data → agent_pipeline|test_reference_families[clarification]|ENGINEERING_PASS|
|AG12|可选参数判断|已有 paged|分页与默认值|agent_data → agent_pipeline|test_reference_families[paged]、test_structured_defaults_and_import|ENGINEERING_PASS|
|AG13|参数约束理解|已有 table|精确筛选条件|agent_data → agent_pipeline|test_reference_families[table]|ENGINEERING_PASS|
|AG14|未知工具处理|已有 permission|未知调用拒绝及留出评测|agent_data → agent_pipeline|test_reject_bad_actions|ENGINEERING_PASS|
|AG15|工具返回理解|已有 inventory|反事实库存世界|agent_data → agent_pipeline|test_reference_families[inventory]|ENGINEERING_PASS|
|AG16|目标理解|缺少该场景|计算实际缺口|agent_data → agent_pipeline|test_extended_views[handoff]|ENGINEERING_PASS|
|AG17|任务分解|已有 plan|计划后执行|agent_data → agent_pipeline|test_reference_families[plan]|ENGINEERING_PASS|
|AG18|执行顺序判断|已有 workflow|草稿到提交|agent_data → agent_pipeline|test_reference_families[workflow]|ENGINEERING_PASS|
|AG19|依赖关系理解|缺少该场景|观察字段绑定|agent_data → agent_pipeline|test_extended_views[handoff]|ENGINEERING_PASS|
|AG20|多步连续调用|已有 chain|链式读取|agent_data → agent_pipeline|test_reference_families[chain]|ENGINEERING_PASS|
|AG21|多工具组合|缺少该场景|订单库存计算器串联|agent_data → agent_pipeline|test_extended_views[handoff]|ENGINEERING_PASS|
|AG22|独立任务识别|已有 parallel|独立查询批处理|agent_data → agent_pipeline|test_reference_families[parallel]|ENGINEERING_PASS|
|AG23|分支决策|缺少该场景|未命中后保留首项|agent_data → agent_pipeline|test_extended_views[partial]|ENGINEERING_PASS|
|AG24|动态重新规划|已有 fallback|失败后切换路径|agent_data → agent_pipeline|test_reference_families[fallback]|ENGINEERING_PASS|
|AG25|任务终止判断|已有 budget|工具步数限制|agent_data → agent_pipeline|test_reference_families[budget]|ENGINEERING_PASS|
|AG26|多轮上下文理解|已有 revise|用户中途更正|agent_data → agent_pipeline|test_reference_families[revise]|ENGINEERING_PASS|
|AG27|历史参数复用|已有 memory|复用历史条件|agent_data → agent_pipeline|test_reference_families[memory]|ENGINEERING_PASS|
|AG28|指代消解|缺少该场景|指向最初的订单|agent_data → agent_pipeline|test_extended_views[long_context]|ENGINEERING_PASS|
|AG29|状态跟踪|已有 workflow|提交后核对状态|agent_data → agent_pipeline|test_reference_families[workflow]|ENGINEERING_PASS|
|AG30|实体一致性|缺少该场景|相似订单消歧|agent_data → agent_pipeline|test_extended_views[long_context]|ENGINEERING_PASS|
|AG31|约束保持|已有 withdraw|撤回后限制动作|agent_data → agent_pipeline|test_reference_families[withdraw]|ENGINEERING_PASS|
|AG32|信息更新|已有 revise|更新参数后再查|agent_data → agent_pipeline|test_reference_families[revise]|ENGINEERING_PASS|
|AG33|长上下文检索|缺少该场景|插入48条干扰|agent_data → agent_pipeline|test_extended_views[long_context]|ENGINEERING_PASS|
|AG34|无关信息过滤|缺少该场景|保留原始单号|agent_data → agent_pipeline|test_extended_views[long_context]|ENGINEERING_PASS|
|AG35|跨步骤信息整合|缺少该场景|两次查询后求和|agent_data → agent_pipeline|test_extended_views[reconcile]|ENGINEERING_PASS|
|AG36|工具错误识别|已有 retry|暂时失败再查询|agent_data → agent_pipeline|test_reference_families[retry]|ENGINEERING_PASS|
|AG37|参数错误修正|已有 correct|修正调用参数|agent_data → agent_pipeline|test_reference_families[correct]|ENGINEERING_PASS|
|AG38|缺失信息补充|已有 clarification|先请求补全|agent_data → agent_pipeline|test_reference_families[clarification]|ENGINEERING_PASS|
|AG39|工具不可用处理|已有 fallback|备用路径|agent_data → agent_pipeline|test_reference_families[fallback]|ENGINEERING_PASS|
|AG40|空结果处理|缺少该场景|空表结果单独作答|agent_data → agent_pipeline|test_extended_views[empty]|ENGINEERING_PASS|
|AG41|重复调用抑制|已有 idempotency|超时后查状态|agent_data → agent_pipeline|test_reference_families[idempotency]|ENGINEERING_PASS|
|AG42|结果复核|已有 crosscheck|交叉核对来源|agent_data → agent_pipeline|test_reference_families[crosscheck]|ENGINEERING_PASS|
|AG43|自我纠错|已有 correct|错误动作不监督|agent_data → agent_pipeline|test_reference_families[correct]|ENGINEERING_PASS|
|AG44|部分成功处理|缺少该场景|逐项说明未找到|agent_data → agent_pipeline|test_extended_views[partial]|ENGINEERING_PASS|
|AG45|虚假成功抑制|缺少该场景|缺证据的成功声明拒绝|agent_data → agent_pipeline|test_extended_views[partial]|ENGINEERING_PASS|
|AG46|Agent SFT|已有动作监督|两条入口掩码一致|agent_pipeline|test_agent_real_sft_resume|ENGINEERING_PASS|
|AG47|Agent Cold Start|已有阶段编译|新增独立冷启动配方|agent_pipeline|cold.log|ENGINEERING_PASS|
|AG48|Agent Distillation|本地原生教师|增加 Qwen 本地回放门禁|agent_data distill|test_kd_accepts_only_real_replay、kd-qwen.log|NOT_VERIFIED|
|AG49|Agent Preference|已有偏好视图|扩展六家族分叉对|agent_data generate|test_extended_views|ENGINEERING_PASS|
|AG50|Agent DPO|已有 DPO|检查真实局部动作更新|agent_pipeline|test_agent_real_dpo|ENGINEERING_PASS|
|AG51|Agent RLVR|预取改变采样|版本化随机序列与四步更新|agent_train|exact-cpu.log、exact-cuda.log|ENGINEERING_PASS|
|AG52|Joint RLVR|多域控制|补充分任务更新统计|rlvr_train|test_joint_resume、joint.log|ENGINEERING_PASS|
|AG53|Process Reward|已有进度奖励|保留受限进展判定|agent_train|test_reward_guard_and_disabled_execution|ENGINEERING_PASS|
|AG54|Outcome Reward|终态核验|部分失败与证据校验|agent_train|test_extended_views|ENGINEERING_PASS|
|AG55|Credit Assignment|已有轮折扣|校验动作长度与归约|agent_train|test_agent_controlled_policy_update|ENGINEERING_PASS|
|AG56|Agent Curriculum|原有等级|扩至9级并配 dev 门槛|agent_train|test_dev_only_and_formal_recipes|ENGINEERING_PASS|
|AG57|未见工具泛化|别名留出|增加训练别名及独立评测|agent_eval|test_all_interventions_and_named_holdouts|NOT_VERIFIED|
|AG58|未见任务组合|组合留出|拓展组合并冻结测试集|agent_eval|generalization.json|NOT_VERIFIED|
|AG59|安全与权限判断|已有撤权|保留撤权和观察注入防护|agent_train|test_withdrawal_and_untrusted_tool_text_cannot_grant_permission|ENGINEERING_PASS|
|AG60|能力回归评测|通用评测|加入12轮前后配对探针|zh_eval|before.json、after.json|NOT_VERIFIED|

## 交付边界

[调用链](AGENT_CAPABILITY_AUDIT.md) · [保留清单](AGENT_PLATFORM_REMOVAL.md) · [数据](AGENT_DATASET_REPORT.md) · [奖励](AGENT_REWARD_AUDIT.md) · [回归](AGENT_TRAINING_TEST_REPORT.md) · [性能](AGENT_TRAINING_BENCHMARK.md)

证据包 micro/policy/model_000004.pt 的 SHA256 为 `90a5437fcedb5e92b2a55ee4d575409c456c58d7054e17182e44b476beec8d96`。请连同同目录元数据和 tokenizer 使用。该权重仅为微型训练产物。
