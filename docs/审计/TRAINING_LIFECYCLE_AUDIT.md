# 文字训练生命周期

本报告绑定 [总审计中的本地内容清单](FULL_REPOSITORY_AUDIT.md)。 “完整”表示在所列粒度验证了输入、执行与出口。“部分”表示有实现，但覆盖条件、恢复或质量证据有限。各阶段的规模和准入门槛仍须单独验收。

## 入口和边界

`runs/{4060_full,A800,A100}.sh` → scripts/launch_text.py::main → scripts/training_cycle.py::run_cycle。GPU 运行要求恰好一张可见卡，不接受嵌套 torchrun。前两个基础训练器由 train_direct 启动，MID 由 mid_train.compile_plan 展开，原生后训练由 stage_pipeline.run_pipeline 编排，再调用 stage_train.train_stage。每一阶段从上一个获准模型开始，候选未通过保留此前晋级结果。严格模式最终产出 training_candidates.json，选择与封存测试独立运行。以下路径相对于项目根目录。

表内“阶段 AdamW”指按成功更新编号重建 5% 预热及衰减的单组优化器，默认 1e−5，可覆盖。阶段检查点含模型、词表、父 ID、绑定配置、前后验证、逐 rank 状态和优化器。中途可从已提交步恢复，未保存步可能重算。各命令的调度细节见 [学习率](LEARNING_RATE_AUDIT.md)，状态契约见 [续训](CHECKPOINT_RESUME_AUDIT.md)。

|环节与状态|入口、输入与有效目标|优化器、产物、验证及恢复|回归证据或缺口|
|---|---|---|---|
|采集，部分|tasks/common.py Hub 缓存，scripts/prepare_formal_data.py::prepare 本地来源|分片校验、清单提交，复用完整文件，损坏重试，无模型更新|test_offline_preflight，未证实任意公网断点|
|清洗，部分|data/parquet/quality.py、scripts/text_inventory.py::prepare_view，原始文本及对话|源与目标指纹、排除集、锁和原子发布，缓存可复验|test_text_integrity，精确去重已跑，语义污染待查|
|编码切分与 packing，完整（小模型）|nanochat/dataloader.py、tasks/lccc.py、ConversationPacker，BOS 对齐、标签错位和回复掩码|游标与缓冲区随训练保存，逐步回放|test_document_boundaries、test_dataloader_resume|
|混合课程，部分|stage_train.sampling_schedule、FairSampler、continual.Continual，训练和回放|按步切换，随机数及来源计数随状态恢复，检验有限正总和及分辨率|test_training_fairness、test_continual，联合任务长程未跑|
|Tokenizer，完整（本地）|scripts/tok_train.py::sampling_inputs，训练集 BPE、特殊 token|来源校验，保存 tokenizer 目录，恢复时身份绑定|test_tok_train_provenance、test_tokenizer，RTX 实训|
|BASE，完整（小规模）|scripts/base_train.py 主循环，随机初始化、下一 token CE，正式含 FIM|Muon + AdamW、分段 LR、BPB、checkpoint 与 SIGTERM 恢复|test_base_four_step_resume，实卡 20 步，未达晋级|
|索引器，部分|scripts/indexer_train.py，DSA 检索监督加 LM 项|选定参数 AdamW，按文档窗口和检索质量验证，最终写模型，不承担中途精确恢复|test_indexer_observer、test_training_cycle，正式 32 篇未跑|
|MID/CPT，部分|scripts/mid_train.py、scripts/cpt_train.py，知识、数学、代码、逻辑、指令、长文、融合|阶段 AdamW，CE、FIM 或 KD，回放和独立验证，传递 BASE 的优化器组峰值|test_stage_training、test_cpt_routes，实跑单段及中断恢复|
|长上下文，部分|training_routes/context_extension.py，按阶段扩至 4096|沿用 CPT 训练，context_curriculum 做层级和退化检查|test_context_curriculum、test_context_eval，未证明长文能力|
|SFT，完整（小规模）|scripts/chat_sft.py、chat_sft_core.py，完整指令回复、局部加权|Muon + AdamW，继承峰值再调度，按监督数归一。最后模型先发布，独立终评缺失时补验|test_sft_trajectory、test_sft_early_stopping、test_text_curriculum_smoke|
|Cold start，部分|nanochat/reasoning/tasks.py::check_cold，技能覆盖、带答案示范|通过 distill 执行序列 CE、阶段 AdamW 和损失门槛|test_reasoning_protocol、test_training_cycle，正式未晋级至此|
|Preference，完整（样例）|nanochat/training_routes/encoding.py::encode_row，同问题的偏好对|构建双回复掩码和有效标签，身份随 DPO 保存|test_stage_training::test_dpo_masks_assistant_history|
|Reward Model，部分|scripts/reward_train.py::fit，冻结特征加分类头，pair / outcome|AdamW .01，BCE、验证选优，按源 ID 加载头。无通用奖励模型中断实测|test_online_reward、test_reward_system|
|DPO，部分|scripts/chat_dpo.py、training_routes/preference.py，chosen 与 rejected 的回复 logp 差|默认冻结参考，−log σ(β(Δπ−Δref))，阶段 AdamW，loss 和偏好准确率；需显式提供训练和验证对|CPU 一次真实更新，test_stage_training，未跑生产偏好集|
|RLHF，部分|可选奖励头和 scripts/chat_rl.py、rlvr_train.py::learned_score|学习奖励可混入策略目标，独立 legacy RL 保存尝试和成功步|test_chat_rl_checkpoint；没有完整真人标注、奖励校准和上线验收|
|GRPO，部分|training_routes/advantages.py、policy.py::policy_update，组内优势|按分支使用 clip、KL、组归一，多轮策略与简单单轮路径分开|test_joint_control、test_training_routes，未验证正式 500 步|
|RLVR，部分|scripts/rlvr_train.py::rollout、backward_group，验证器与采样|阶段 AdamW，无奖励差异拒绝，检查 verified_accuracy，恢复记录策略来源|实测零差异拒绝和有差异更新，test_agent_environments|
|Agent 与自改进，部分|nanochat/agent/session.py::Session、scripts/self_improve.py::run，受限任务、失败修订、独立 dev|Agent 用 RLVR，修订后以蒸馏候选再晋级，最多三轮，耐心 2|test_reasoning_loop、test_agent_environments，未实跑整套修订周期|
|Safety，部分|eval/fixed_scoring.py 及受限操作验证，拒答和澄清样本|可作为 SFT/偏好或评测资料，未接入独立安全训练与发布门槛|test_agent_environments::test_tool_denials，未形成完整安全验收|
|Distillation，部分|scripts/qwen4_teacher.py、distill_train.py；默认 Qwen4 文本、学生分词，另有同词表软目标|序列 CE 或温度 KL 组合，阶段 AdamW，清单和前后损失验证|test_qwen4_teacher，真实离线包 20+6。新 CPU 全链使用合成教师，不能替代教师效果实验|
|量化，部分|nanochat/mx_quant.py、inference.py、qwen_inference.py，权重打包与可选 QAT|推理读权重或训练内假量化，不默认改正式参数|test_mx_quant、test_inference_weights，原生大模型压缩未验|
|剪枝，缺失|未见正式结构化剪枝配方|稀疏注意力与条件路由不提供权重剪枝、重建和恢复合同|无生产验收|
|模型合并，未接入|未见正式多检查点合并和准入流程|分片恢复、教师混合、适配器装载不构成模型合并|无独立合并回归|
|Evaluation，部分|eval/fixed_eval.py::main、promotion.py、strict.py::select/final|检查输出 ID、题集和清单摘要，开发选优、最终只报冻结模型|test_strict_evaluation、test_strict_run。未提供独立 22 项实测外部报告|
|Inference，完整（基础文本）|nanochat/engine.py::Engine.generate_steps、generate_batch，按已保存词表采样和终止|无梯度。生成时见到真实模型 ID 与报告一致，缓存不写回训练|test_engine、test_kv_cache_gpt；分页服务待验|

## 实跑和复用限制

[CPU 轨迹](../../outputs/deep_text_audit/cpu_chain.json)采用 280 词表、单层 64 维、独立进程。主动中断后恢复 BASE，接续 CPT、SFT、文本蒸馏、RLVR、DPO、加载生成与固定题评分。正式 SH 仍受两套中文能力门槛和后续验证器约束。手工把拒绝的模型标为已晋级、用盲测集挖失败题、降低门槛以跑完流程都会破坏验收。索引器与七段 MID、联合策略、可选偏好和自改进尚未在同一正式运行里串行获准。老版 scripts/post_train.py、chat_rl.py 与 Qwen 适配器各有独立恢复和评分口径，不与 V2 互换。

## Phase 17 补充验证

原先的阶段审计结论保留。新增[离线文字评测和推理对照](../phase17.md)，用于开发集诊断，未改变正式训练与晋级选择。微型检查点出现 34/34 正常结束且 0/34 答案通过的现象。训练后仍需核查任务正确率、未判定样本和实际生成预算。默认关闭连续请求缓存池，生产性能和模型能力未验收。
