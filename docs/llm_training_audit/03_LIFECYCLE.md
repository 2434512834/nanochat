# 78 项能力与实现清单

按纯文字 D32 默认、可选分支与真实验证区分。文件为代表性实现，入口为触发它的模块或相关数据消费者。独立指能单独调用或通过阶段入口使用，串联指有上游或下游连接。正式列 PASS 表示配方调用，PARTIAL 表示可选或需外部步骤，NOT APPLICABLE 表示默认未选用。恢复列仅 BASE 与 SFT 的受测小配置按精确轨迹计 PASS，其他支持子集或只能重跑。数学列针对完整目标，单个计算对照通过仍可能是 PARTIAL。测试列给出关联用例名，不等于本次执行通过。能力指独立、同预算、同版本的提升证据。必指实现目标所需能力，选指可替代技术或产品环节。最后一列均为待补或复核事项。MISSING 限本仓库原生训练闭环。

|编号|环节|实现|文件|入口|正式|数学|独立|串联|恢复|关联测试 tests/test_*.py|能力|必要性|缺口与补全方向|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|1|数据采集|PARTIAL|nanochat/dataset.py|scripts.prepare_formal_data|NOT VERIFIED|NOT APPLICABLE|PARTIAL|PARTIAL|NOT APPLICABLE|dataset|NOT VERIFIED|必|适配特定输入，补抓取许可与快照|
|2|清洗|PARTIAL|scripts/prepare_lccc_raw.py|scripts.prepare_formal_data|NOT APPLICABLE|NOT APPLICABLE|PARTIAL|PARTIAL|NOT APPLICABLE|dataset|NOT VERIFIED|必|多源规则差异，保留拒收明细|
|3|质量过滤|PARTIAL|nanochat/training_routes/admission.py|scripts.stage_train|PASS|NOT VERIFIED|PARTIAL|PASS|NOT APPLICABLE|stage_input_integrity|NOT VERIFIED|必|结构守卫不能保证事实，补领域抽检|
|4|去重|PARTIAL|scripts/d32_lccc.py|scripts.d32_lccc|NOT VERIFIED|NOT VERIFIED|PASS|NOT APPLICABLE|NOT APPLICABLE|text_integrity|NOT VERIFIED|必|归一化精确去重，扩展跨源近重复|
|5|污染检测|PARTIAL|nanochat/training_routes/pipeline_audit.py|scripts.training_cycle|PASS|NOT VERIFIED|PARTIAL|PASS|NOT APPLICABLE|lifecycle_budget|NOT VERIFIED|必|奖励已纳入，补语义和外部来源|
|6|来源与版本|PARTIAL|scripts/text_inventory.py|scripts.launch_text|PASS|NOT APPLICABLE|PARTIAL|PASS|NOT APPLICABLE|text_integrity|NOT VERIFIED|必|视图摘要，补外部教师训练谱系|
|7|分类与标签|PARTIAL|data/capability_tasks.py|scripts.prepare_formal_data|PARTIAL|NOT APPLICABLE|PARTIAL|PARTIAL|NOT APPLICABLE|text_skills|NOT VERIFIED|必|领域标签存在，补抽检一致性|
|8|数据配比|PASS|nanochat/training_routes/sampling.py|scripts.mid_train|PASS|NOT VERIFIED|PARTIAL|PASS|PARTIAL|training_fairness|NOT VERIFIED|必|权重不保证实际主任务量，增加预算|
|9|质量评分|PARTIAL|scripts/reward_train.py|scripts.reward_train|NOT APPLICABLE|NOT VERIFIED|PASS|NOT APPLICABLE|NOT APPLICABLE|reward_system|NOT VERIFIED|选|线性质量头，需域外校准|
|10|难度评分|PARTIAL|nanochat/reasoning/scaling.py|scripts.reasoning_search|NOT APPLICABLE|NOT VERIFIED|PARTIAL|PARTIAL|NOT APPLICABLE|reasoning_search|NOT VERIFIED|选|启发式难度，需按通过率校准|
|11|Tokenizer训练|PASS|scripts/tok_train.py|scripts.tok_train|PASS|NOT VERIFIED|PASS|PASS|NOT APPLICABLE|tok_train_provenance|NOT VERIFIED|必|训练分片来源与正式新词表需验收|
|12|Tokenizer评测|PARTIAL|eval/tok_eval.py|eval.tok_eval|NOT APPLICABLE|NOT VERIFIED|PASS|NOT APPLICABLE|NOT APPLICABLE|tokenizer|NOT VERIFIED|必|压缩与中英代码覆盖需固化门槛|
|13|编码|PASS|nanochat/tokenizer.py|scripts.base_train|PASS|NOT VERIFIED|PARTIAL|PASS|PARTIAL|tokenizer|NOT VERIFIED|必|旧快照须绑定特殊ID|
|14|Packing|PASS|nanochat/dataloader.py|scripts.base_train|PASS|PARTIAL|PARTIAL|PASS|PASS|dataloader_resume|NOT VERIFIED|必|变长窗口要区分截断与重复|
|15|文档隔离|PASS|nanochat/gpt.py|scripts.base_train|PASS|PARTIAL|PARTIAL|PASS|PASS|document_boundaries|NOT VERIFIED|必|各后端因果和段边界需独立回归|
|16|采样乱序|PASS|nanochat/training_routes/fairness.py|scripts.cpt_train|PARTIAL|PARTIAL|PARTIAL|PASS|PARTIAL|lifecycle_budget|NOT VERIFIED|必|物理行覆盖仅适用受限公平路线|
|17|初始化|PASS|nanochat/gpt.py|scripts.base_train|PASS|PARTIAL|PARTIAL|PASS|NOT APPLICABLE|base_four_step_resume|NOT VERIFIED|必|权重尺度需多深度复核|
|18|Scaling律|PARTIAL|scripts/scaling_law.py|scripts.scaling_law|NOT APPLICABLE|NOT VERIFIED|PASS|NOT APPLICABLE|NOT APPLICABLE|training_plan|NOT VERIFIED|选|缺跨规模实测拟合与外推误差|
|19|BASE|PASS|scripts/base_train.py|scripts.base_train|PASS|PARTIAL|PASS|PASS|PASS|base_four_step_resume|NOT VERIFIED|必|短CPU轨迹已验，D32未放行|
|20|持续预训练|PASS|scripts/cpt_train.py|scripts.cpt_train|PASS|PARTIAL|PASS|PASS|PARTIAL|stage_training|NOT VERIFIED|选|主监督量和覆盖已约束，需正式数据|
|21|MID|PASS|scripts/mid_train.py|scripts.mid_train|PASS|PARTIAL|PASS|PASS|PARTIAL|mid_budget|NOT VERIFIED|选|七段实跑，缺等算力消融|
|22|课程学习|PARTIAL|scripts/reasoning_curriculum.py|scripts.mid_train|PASS|NOT VERIFIED|PARTIAL|PASS|PARTIAL|context_curriculum|NOT VERIFIED|选|有阶段顺序，缺全域能力反馈|
|23|多任务|PARTIAL|nanochat/training_routes/joint.py|scripts.rlvr_train|PASS|NOT VERIFIED|PARTIAL|PASS|PARTIAL|joint_control|NOT VERIFIED|必|有域控制，缺真实多域正信号|
|24|领域适配|PARTIAL|nanochat/training_routes/sampling.py|scripts.cpt_train|PASS|NOT VERIFIED|PARTIAL|PASS|PARTIAL|cpt_routes|NOT VERIFIED|选|回放不能保证域外保持|
|25|知识|PARTIAL|nanochat/training_routes/encoding.py|scripts.mid_train|PASS|NOT VERIFIED|PARTIAL|PASS|PARTIAL|stage_training|NOT VERIFIED|必|CE不能证明长期记忆|
|26|数学|PARTIAL|data/reasoning_corpus.py|scripts.mid_train|PASS|NOT VERIFIED|PARTIAL|PASS|PARTIAL|reasoning_corpus|NOT VERIFIED|必|补数值范围与未见结构拆分|
|27|代码|PARTIAL|nanochat/training_routes/fim.py|scripts.cpt_train|PASS|PARTIAL|PARTIAL|PASS|PARTIAL|cpt_routes|NOT VERIFIED|选|FIM通过管线，执行验证受阻|
|28|逻辑|PARTIAL|data/verifiable_tasks.py|scripts.mid_train|PASS|NOT VERIFIED|PARTIAL|PASS|PARTIAL|reasoning_loop|NOT VERIFIED|必|缺新规则迁移证据|
|29|指令|PARTIAL|nanochat/training_routes/encoding.py|scripts.mid_train|PASS|NOT VERIFIED|PARTIAL|PASS|PARTIAL|stage_training|NOT VERIFIED|必|文本CE与回复监督分开验收|
|30|长上下文|PARTIAL|nanochat/training_routes/context_extension.py|scripts.cpt_train|PASS|PARTIAL|PARTIAL|PASS|PARTIAL|context_curriculum|NOT VERIFIED|选|长主窗口门槛，需长距任务对照|
|31|SFT|PASS|scripts/chat_sft.py|scripts.chat_sft|PASS|PARTIAL|PASS|PASS|PASS|sft_trajectory|NOT VERIFIED|必|已验证父链，未验证通用提升|
|32|多轮|PARTIAL|nanochat/chat_protocol.py|scripts.chat_sft|PASS|PARTIAL|PARTIAL|PASS|PASS|chat_protocol|NOT VERIFIED|必|补跨轮事实和结束率评价|
|33|推理冷启动|PASS|scripts/cold_start.py|scripts.cold_start|PASS|PARTIAL|PASS|PASS|PARTIAL|reasoning_loop|NOT VERIFIED|选|轨迹质量未验收|
|34|推理链|PARTIAL|nanochat/reasoning/tasks.py|scripts.cold_start|PASS|NOT VERIFIED|PARTIAL|PASS|PARTIAL|reasoning_protocol|NOT VERIFIED|选|能监督步骤，需步骤反事实测验|
|35|过程监督|PARTIAL|scripts/reward_train.py|scripts.reward_train|NOT APPLICABLE|NOT VERIFIED|PASS|PARTIAL|NOT APPLICABLE|reward_system|NOT VERIFIED|选|行前缀标签不能代表因果依赖|
|36|结果监督|PARTIAL|nanochat/rewards/__init__.py|scripts.rlvr_train|PASS|NOT VERIFIED|PARTIAL|PASS|PARTIAL|reward_system|NOT VERIFIED|必|规则和结果头分开报告|
|37|拒绝采样|PARTIAL|scripts/self_improve.py|scripts.self_improve|PASS|NOT VERIFIED|PASS|PARTIAL|PARTIAL|reasoning_loop|NOT VERIFIED|选|无合格修订即停|
|38|知识蒸馏|PASS|nanochat/training_routes/distillation.py|scripts.distill_train|PARTIAL|PARTIAL|PASS|PASS|PARTIAL|stage_training|NOT VERIFIED|选|教师包与验证需独立|
|39|在线蒸馏|PARTIAL|scripts/stage_train.py|scripts.distill_train|NOT APPLICABLE|NOT VERIFIED|PASS|PARTIAL|PARTIAL|online_reward|NOT VERIFIED|选|有学生采样和软目标，专家路线受限|
|40|偏好学习|PARTIAL|scripts/online_pair.py|scripts.chat_dpo|PARTIAL|NOT VERIFIED|PASS|PARTIAL|PARTIAL|review_dpo_pair|NOT VERIFIED|选|缺多标注者一致性和重采闭环|
|41|奖励模型|PARTIAL|scripts/reward_train.py|scripts.reward_train|NOT APPLICABLE|NOT VERIFIED|PASS|PARTIAL|NOT APPLICABLE|reward_system|NOT VERIFIED|选|冻结表示，需独立骨干|
|42|过程奖励|PARTIAL|scripts/rlvr_train.py|scripts.reward_train|NOT APPLICABLE|NOT VERIFIED|PASS|PARTIAL|NOT APPLICABLE|lifecycle_budget|NOT VERIFIED|选|前缀最小值偏向短答案|
|43|结果奖励|PARTIAL|scripts/reward_train.py|scripts.reward_train|NOT APPLICABLE|NOT VERIFIED|PASS|PARTIAL|NOT APPLICABLE|online_reward|NOT VERIFIED|选|验证集选轮，补独立测试|
|44|DPO|PASS|nanochat/stage_objectives.py|scripts.chat_dpo|PARTIAL|PARTIAL|PASS|PASS|PARTIAL|lifecycle_budget|NOT VERIFIED|选|序列长度偏差需分桶|
|45|IPO|PARTIAL|nanochat/training_routes/preference.py|scripts.chat_dpo|NOT APPLICABLE|PARTIAL|PASS|PARTIAL|PARTIAL|lifecycle_budget|NOT VERIFIED|选|长度归一变体|
|46|SimPO|PASS|nanochat/training_routes/preference.py|scripts.chat_dpo|PARTIAL|PARTIAL|PASS|PARTIAL|PARTIAL|lifecycle_budget|NOT VERIFIED|选|无参考，间隔需校准|
|47|RLHF|PARTIAL|scripts/online_pair.py|scripts.chat_dpo|NOT APPLICABLE|NOT VERIFIED|PARTIAL|PARTIAL|PARTIAL|online_reward|NOT VERIFIED|选|支持偏好对，缺人类反馈循环|
|48|RLAIF|PARTIAL|scripts/reward_train.py|scripts.chat_dpo|NOT APPLICABLE|NOT VERIFIED|PARTIAL|PARTIAL|PARTIAL|online_reward|NOT VERIFIED|选|可消费AI偏好，缺独立裁判治理|
|49|RLVR|PARTIAL|nanochat/training_routes/policy.py|scripts.rlvr_train|PASS|PARTIAL|PASS|PARTIAL|PARTIAL|group_advantages|NOT VERIFIED|选|无差异实跑停止，需要可学任务|
|50|PPO|MISSING|—|—|NOT APPLICABLE|NOT APPLICABLE|MISSING|MISSING|NOT APPLICABLE|—|NOT APPLICABLE|选|未找到完整critic与GAE管线|
|51|GRPO|PARTIAL|nanochat/training_routes/advantages.py|scripts.rlvr_train|PASS|PARTIAL|PASS|PASS|PARTIAL|group_advantages|NOT VERIFIED|选|优势与策略路线分开，需长程对照|
|52|RLOO|PARTIAL|nanochat/training_routes/advantages.py|scripts.rlvr_train|NOT APPLICABLE|PARTIAL|PASS|PARTIAL|PARTIAL|lifecycle_budget|NOT VERIFIED|选|验证优势，未复现完整论文|
|53|DAPO|PARTIAL|nanochat/training_routes/policy.py|scripts.rlvr_train|NOT APPLICABLE|PARTIAL|PASS|PARTIAL|PARTIAL|reward_system|NOT VERIFIED|选|支持非对称裁剪与重采，非全配方|
|54|联合强化学习|PARTIAL|nanochat/training_routes/joint.py|scripts.rlvr_train|PASS|NOT VERIFIED|PASS|PARTIAL|PARTIAL|joint_control|NOT VERIFIED|选|真实多域增益未验|
|55|在线强化学习|PARTIAL|nanochat/rollout/__init__.py|scripts.rlvr_train|PASS|NOT VERIFIED|PASS|PARTIAL|PARTIAL|reward_system|NOT VERIFIED|选|需陈旧策略和延迟压力测试|
|56|困难样本|PARTIAL|scripts/self_improve.py|scripts.self_improve|PASS|NOT VERIFIED|PASS|PARTIAL|PARTIAL|reasoning_loop|NOT VERIFIED|选|失败挖掘依赖首答和验证器|
|57|自我纠错|PARTIAL|scripts/reasoning_search.py|scripts.reasoning_search|PARTIAL|NOT VERIFIED|PASS|PARTIAL|PARTIAL|reasoning_search|NOT VERIFIED|选|需同时统计改对和改错|
|58|自我反思|PARTIAL|nanochat/reasoning/scaling.py|scripts.reasoning_search|NOT APPLICABLE|NOT VERIFIED|PARTIAL|PARTIAL|NOT APPLICABLE|reasoning_search|NOT VERIFIED|选|可修订，缺独立反思目标|
|59|自我提升|PARTIAL|scripts/self_improve.py|scripts.self_improve|PASS|NOT VERIFIED|PASS|PARTIAL|PARTIAL|reasoning_loop|NOT VERIFIED|选|无修订未更新|
|60|持续学习|PARTIAL|nanochat/training_routes/continual.py|scripts.cpt_train|PARTIAL|NOT VERIFIED|PASS|PARTIAL|PARTIAL|continual|NOT VERIFIED|选|缺长期版本序列|
|61|防遗忘|PARTIAL|eval/promotion.py|scripts.training_cycle|PASS|NOT VERIFIED|PARTIAL|PASS|PARTIAL|cycle_gates|NOT VERIFIED|必|保留集覆盖不足，需多域回归|
|62|安全对齐|PARTIAL|nanochat/rewards/__init__.py|scripts.rlvr_train|NOT APPLICABLE|NOT VERIFIED|PARTIAL|PARTIAL|PARTIAL|reward_system|NOT VERIFIED|必|局部信号，缺完整拒答和误拒训练|
|63|真实性|PARTIAL|scripts/evidence_train.py|scripts.evidence_train|NOT APPLICABLE|NOT VERIFIED|PASS|NOT APPLICABLE|PARTIAL|evidence_training|NOT VERIFIED|必|单进程证据训练需独立事实验证|
|64|幻觉抑制|PARTIAL|eval/faithfulness_review.py|eval.faithfulness_review|NOT APPLICABLE|NOT VERIFIED|PASS|NOT APPLICABLE|NOT APPLICABLE|lifecycle_review|NOT VERIFIED|必|已可盲审，缺独立训练闭环|
|65|不确定性校准|PARTIAL|scripts/reasoning_search.py|scripts.reasoning_search|PARTIAL|PARTIAL|PASS|PARTIAL|NOT APPLICABLE|reasoning_search|NOT VERIFIED|必|有指标，缺通用模型置信度校准|
|66|指令遵循|PARTIAL|eval/strict_run.py|scripts.chat_sft|PASS|NOT VERIFIED|PASS|PASS|PARTIAL|strict_run|NOT VERIFIED|必|IFEval需外部报告|
|67|工具调用|PARTIAL|nanochat/agent/train.py|nanochat.agent.train|PASS|NOT VERIFIED|PASS|PARTIAL|PARTIAL|agent_environments|NOT VERIFIED|选|需真实工具契约和隔离环境|
|68|Agent|PARTIAL|scripts/agent_train.py|nanochat.agent.train|PASS|NOT VERIFIED|PASS|PARTIAL|PARTIAL|agent_environments|NOT VERIFIED|选|实跑无有效策略更新|
|69|推理时计算|PARTIAL|nanochat/reasoning/scaling.py|scripts.reasoning_search|PARTIAL|NOT VERIFIED|PASS|PARTIAL|NOT APPLICABLE|reasoning_search|NOT VERIFIED|选|搜索和首答必须分列|
|70|自动评测|PASS|eval/fixed_eval.py|eval.fixed_eval|PASS|PARTIAL|PARTIAL|PASS|NOT APPLICABLE|cycle_gates|NOT VERIFIED|必|覆盖固定题，不替代开放盲审|
|71|开发集选模|PASS|eval/strict.py|eval.strict_run|PARTIAL|NOT APPLICABLE|PASS|PARTIAL|PARTIAL|strict_evaluation|NOT VERIFIED|必|训练后另起选择流程|
|72|最终保留集|PASS|eval/strict_run.py|eval.strict_run|PARTIAL|NOT APPLICABLE|PASS|PARTIAL|NOT APPLICABLE|strict_run|NOT VERIFIED|必|固定单版本，未运行正式题|
|73|恢复回滚|PARTIAL|nanochat/checkpoint_manager.py|scripts.training_cycle|PASS|NOT APPLICABLE|PASS|PASS|PARTIAL|checkpoint_manager|NOT VERIFIED|必|原子提交与保留父版本，缺弹性重分片|
|74|模型导出|PARTIAL|scripts/export_model_config.py|scripts.export_model_config|NOT APPLICABLE|NOT APPLICABLE|PASS|NOT APPLICABLE|NOT APPLICABLE|model_config|NOT VERIFIED|选|配置导出不能代表完整互操作|
|75|量化|PARTIAL|nanochat/mx_quant.py|scripts.qwen_quant_check|NOT APPLICABLE|NOT VERIFIED|PARTIAL|NOT APPLICABLE|NOT APPLICABLE|mx_quant|NOT VERIFIED|选|低精度及第三方探针，缺原生全权重部署验收|
|76|模型剪枝|MISSING|—|—|NOT APPLICABLE|NOT APPLICABLE|MISSING|MISSING|NOT APPLICABLE|—|NOT APPLICABLE|选|未见原生权重剪枝闭环|
|77|模型合并|MISSING|—|—|NOT APPLICABLE|NOT APPLICABLE|MISSING|MISSING|NOT APPLICABLE|—|NOT APPLICABLE|选|未见跨检查点合并和验收|
|78|推理一致性|PARTIAL|nanochat/engine.py|scripts.chat_serve|NOT APPLICABLE|NOT VERIFIED|PASS|NOT APPLICABLE|NOT APPLICABLE|engine|NOT VERIFIED|必|需缓存合批及服务跨后端对照|

训练质量另见 [实测](../../实验报告/专项测试/20_REGRESSION_RESULTS.md)。没有将模型配置导出、源代码清理、第三方量化探针分别充当权重导出、模型剪枝或自有模型量化验收。
