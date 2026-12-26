# 永久回归清单

**曾经出现过问题**　下表保留原审计时的判断。后续 A800 审计、4060 Ti 复验和 23 项联合能力的逐项记录见 [TEXT 问题登记](TEXT.md)。修复后保留历史标记，当前状态以对应范围的复验证据为准。

对应 [总审计的本地快照](FULL_REPOSITORY_AUDIT.md) 与 docs/regression-audit-policy.md。附件 A 至 I 共 101 条，另列 13 个变体或新发现，允许与原风险交叉。测试短路径默认在 tests/ 内。通过指该行测试覆盖的条件，复现表示探针确认风险。各类未覆盖的设备或路径仍保留。CP 编号见 [检查点审计](CHECKPOINT_RESUME_AUDIT.md)。

|历史问题|当前是否存在|当前代码位置|回归测试或探针|是否通过|结论|
|---|---|---|---|---|---|
|A H2D 数据复制竞争|已有保护|`nanochat/prefetch.py::prefetch`|`test_document_boundaries.py::test_cuda_packed_batches_match_cpu_with_reused_buffers`|通过|队列内容先反序列化，再复制到新分配的锁页内存。不能据此排除其他加载路径竞争|
|A Pinned Memory 生命周期|已有保护|`nanochat/stage_prefetch.py::Transfer.__call__`|`test_stage_prefetch.py::test_cuda_order_across_slot_reuse`|通过|交由 PyTorch 锁页分配器管理异步传输的源缓冲区，无原地循环回写|
|A CUDA Stream 依赖|已有保护|`nanochat/gpu_profiles/graph.py::GraphedTrainStep.__call__`|`test_gpu_profiles.py::test_capture_stream_outlives_graph_without_retaining_model`|通过|预热流先等当前流，再由当前流等待预热流。线程间分开持有捕获流|
|A Tensor 生命周期|已有保护|`nanochat/prefetch.py::prefetch`|`test_cpu_prefetch.py::test_replay_with_unconsumed_ring_and_partial_documents`|通过|从环形队列读出后才释放槽，xy 解包得到视图，传输后记录消费者流。CPU 回放只验证上游数据|
|A CUDA Event|部分覆盖|`nanochat/gpu_profiles/tiles.py::tune`|`test_gpu_profiles.py::test_profile_graph_and_gradients`|通过|记录起止事件并同步结束事件后才取时。预算不足会跳过调优，测到图重放不能单独证明事件路径执行|
|A 非阻塞复制|已有保护|`nanochat/prefetch.py::prefetch`、`nanochat/stage_prefetch.py::Transfer.__call__`|`test_stage_prefetch.py::test_cuda_order_across_slot_reuse`|通过|仅锁页暂存到设备使用异步复制，消费前等待传输流|
|A 跨 Stream 访问|已有保护|`nanochat/stage_prefetch.py::Transfer.__call__`|`test_stage_prefetch.py::test_cuda_order_across_slot_reuse`|通过|等待传输后逐张量 record_stream，测试以两个槽和独立 CUDA 流消费 100 批|
|A GPU 同步|已显式同步计时|`scripts/audit_attention_math.py::gpu_case`|`outputs/attention_math_4060ti_audit.json`|通过 CUDA|测量前、每十步结束及采集事件前均同步，15 组可运行。未证明训练热路径无额外同步|
|A 预取流|已有保护|`nanochat/stage_prefetch.py::_ordered`、`Transfer.__call__`|`test_stage_prefetch.py::test_bounded_stop_and_error`、`test_sft_replay_and_accounting`|通过|核对队列有限、停止和生产者异常传播，SFT 另核对在途批次与计数|
|A CUDA Graph 缓冲区覆盖|已有保护|`nanochat/gpu_profiles/graph.py::GraphedTrainStep.__call__`|`test_gpu_profiles.py::test_profile_graph_and_gradients`、`test_moe_grouped.py::test_default_graph_accumulation`|通过|形状和除数守卫，复制静态输入，恢复梯度缓冲与路由计数。未覆盖多线程重入同一个 step|
|A 输出 Tensor 生命周期|部分覆盖|`nanochat/gpu_profiles/graph.py::GraphedTrainStep.__call__`|`test_gpu_profiles.py::test_capture_stream_outlives_graph_without_retaining_model`|通过|重放损失返回 self.total.clone()。弱引用测试只检查释放，未专测保留前次损失跨多次重放|
|B 梯度溢出|可触发，更新前拦截|`nanochat/optim.py::_check_and_clip_reduced_gradients`|`test_optimizer_gradient_policy.py::test_single_rank_nonfinite_gradient_rejected_before_update`|通过 CPU|拒绝 NaN、Inf，保留更新前状态|
|B 梯度下溢|存在，FP16 无缩放|`nanochat/attention_common.py::Linear.forward`|`test_optimizer_numeric_audit.py::test_four_step_model_precision`|复现 CPU|首步 51,206 个参考非零分量中 50 个变零，未证明带缩放 CUDA 同样发生|
|B 梯度范数溢出|可触发，已拦截|`nanochat/optim.py::_check_and_clip_reduced_gradients`|`test_optimizer_numeric_audit.py::test_adam_square_overflow_is_atomic`|通过 CPU|单值 2e19 触发平方溢出时整步拒绝，1.84e19 仍能更新|
|B NaN / Inf|已修复系数边界|`nanochat/optim.py::_coefficient_error`|`test_optimizer_numeric_audit.py::test_invalid_fp32_adam_coefficients_rejected_before_mutation`|通过 CPU|β 舍入成 1、非法 ε、校正学习率溢出均在写入前拦截|
|B BF16 零梯度|存在舍入损失|`nanochat/gpt.py::GPT.init_weights`、`nanochat/optim.py::adamw_step_fused`|`test_optimizer_numeric_audit.py::test_low_precision_updates_and_accumulation`|复现 CPU|512 次加一停于 256，32 次小更新参数始终为 1。短模型首步未观测 BF16 梯度整体消失|
|B FP16 Loss Scaling|有保护|`nanochat/common.py::unscale_and_check_overflow`|`test_training_stability.py::test_remote_overflow_lowers_scale_on_all_ranks_before_retry`|通过|验证共享溢出信号。真实多 GPU 同步另验|
|B LM Head 梯度异常|有限样例对照|`nanochat/gpt.py::GPT._sparse_supervised_loss`|`test_sparse_lm_head.py::test_sparse_projection_matches_dense_loss_and_gradients`|通过|检查分支损失及全部梯度，不能外推到全部后端|
|B 梯度归约溢出|有保护|`nanochat/optim.py::_wait_for_reductions`、`_check_and_clip_reduced_gradients`|`test_optimizer_gradient_policy.py::test_two_rank_global_norm_clip_and_preupdate_rejection`|通过 Gloo|裁剪前检查归约结果，NCCL 未验|
|B AdamW 二阶矩溢出|本次修复|`nanochat/optim.py::adamw_step_fused`、`_validate_step_inputs`|`test_optimizer_numeric_audit.py::test_half_second_moment_overflow_and_explicit_fp32_state`|通过 CPU|FP16 存储矩只需梯度 2000 即溢出，改为明确拒绝，显式 FP32 状态可继续|
|B Muon Momentum 溢出|已加系数防护|`nanochat/optim.py::_coefficient_error`、`muon_step_fused`|`test_optimizer_numeric_audit.py::test_bad_muon_momentum_rejected_before_late_group_update`|通过 CPU|非有限动量提前拒绝，四步极值组覆盖 1e16|
|B Loss 累积溢出|已修复半精度归约|`nanochat/gpt.py::_supervised_cross_entropy`|test_raw_logits_precision.py::test_raw_loss_uses_float_reduction|通过|修复前平均 CE 为 inf，梯度有限。提升精度后与 FP32 对齐|
|B 加权 Loss 零更新|部分覆盖|`scripts/chat_sft.py` 区域损失归一化和 backward|`test_reasoning_weighted_distributed.py::test_weighted_objective_accumulation_with_unequal_ranks_and_empty_peer`|通过|空 rank 与不等量权重应与全局目标一致|
|B Mask 位置 NaN 污染|评测有隔离|`nanochat/loss_eval.py::evaluate_bpb`|`test_loss_eval.py::test_bpb_ignores_nonfinite_unscored_loss_but_rejects_scored_loss`|通过|不计分非有限值与受监督非有限值必须区分，训练全部反传路径未穷尽|
|C 零监督 Token 仍更新|有保护|`scripts/chat_sft.py` 2005–2027 更新窗口与 `scripts/chat_sft_core.py::effective_token_scale`|`test_chat_sft_core.py::test_committed_schedule_clamps_and_effective_token_scaling`|通过 CPU|全局目标为零不得除法，局部空 rank 仍须参与集合通信|
|C 梯度累积归一化错误|部分覆盖|`scripts/chat_sft_core.py::effective_token_scale`、`scripts/base_train.py` 1878–1893|`test_chat_sft_core.py::test_cpu_gloo_empty_rank_and_short_final_accumulation`|通过 Gloo|全局目标计数修正 AVG，短尾不再除名义累积次数|
|C Microbatch 权重不一致|有参考对照|`nanochat/supervised_loss.py::coefficients_for_window`|`test_reasoning_weighted_distributed.py::test_weighted_objective_accumulation_with_unequal_ranks_and_empty_peer`|通过 Gloo|对照合并样本后一次求梯度，覆盖不等长与零贡献同伴|
|C 全空监督窗口推进训练|有保护，覆盖部分路径|`scripts/base_train.py` 1878、`scripts/chat_sft.py` 2005–2027|`test_document_boundaries.py::test_bos_only_documents_yield_zero_targets_for_global_window_decision`、`test_chat_sft_core.py::test_repeating_all_invalid_source_yields_bounded_empty_batch`|通过 CPU|BASE 全空时更新前报错，SFT 有界重取，测试核对空输入构造，未逐路线注入全空真实训练|
|C Token Loss 与 Sequence Loss 混淆|BASE 恢复已修复|`nanochat/checkpoint_manager.py::_check_state_rank_alignment`、`nanochat/supervised_loss.py::coefficients_for_window`|`test_checkpoint_faults.py::test_base_target_weighting_contract_is_required_for_exact_resume`|通过 CPU|BASE 忽略掩码后按有效 Token 平均，拒绝声明逐序列平均的恢复记录，偏好目标需单独核对|
|C Label Shift 错误|所测样例未见|`scripts/chat_sft_core.py::training_batches`、`scripts/chat_sft.py::packed_to_tensors`|`test_chat_sft_core.py::test_packing_aligns_shifted_targets_document_ids_and_padding`|通过 CPU|逐位核对左移一步的监督与文档编号|
|C Loss Mask 错误|所测样例未见|`nanochat/dataloader.py::tokenizing_distributed_data_loader_with_state_bos_bestfit`|`test_document_boundaries.py::test_packing_masks_only_cross_document_targets_and_replays`|通过 CPU|独立文档策略屏蔽跨文档目标，旧拼接策略另行保留|
|C Padding 参与 Loss|所测样例未见|`scripts/chat_sft_core.py::ConversationPacker.__next__`|`test_chat_sft_core.py::test_packing_aligns_shifted_targets_document_ids_and_padding`|通过 CPU|填充区掩码置零、文档 ID 为 -1，有效目标不含填充|
|C EOS 监督错误|所测样例未见|`scripts/chat_rl_rollout.py::tensorize_rollouts`|`test_chat_rl_rollout.py::test_rl_targets_include_sampled_eos_and_exclude_prompt_tool_and_padding`|通过 CPU|采样 EOS 保留，即使同 ID 作为填充也须按位置排除|
|C Loss Scaling 顺序错误|有保护，硬件范围有限|`nanochat/common.py::unscale_and_check_overflow`、`scripts/base_train.py` 1896|`test_training_stability.py::test_remote_overflow_lowers_scale_on_all_ranks_before_retry`|通过 CPU|反缩放后共同决定是否重试，真实多 GPU FP16 未验|
|D 数据泄漏|限定防护|nanochat/training_routes/pipeline_audit.py::audit_stage_splits、eval/strict.py::check_split|test_strict_evaluation.py::test_freeze_and_holdout|通过|外部清单与冻结排除集复核，仍需可信来源|
|D Train / Validation / Test 重叠|原件重叠，视图已隔离|scripts/text_inventory.py::stage_inputs|test_text_integrity.py::test_filtered_view_is_immutable|通过|全量扫 train、val，原件无 test，不能替代外部盲测|
|D 数据指纹错误|已加强|nanochat/dataset.py::fingerprint_base_validation|test_dataset.py::test_validation_fingerprint_detects_same_size_byte_change|通过|同尺寸改写也须拒绝|
|D 重复数据|有残余|scripts/text_inventory.py::stage_inputs、nanochat/training_routes/sampling.py::prepare_datasets|test_text_integrity.py::test_filtered_view_is_immutable|通过|验证去重，未承诺全量训练内部或近似去重|
|D 分片不完整|有保护|tasks/common.py::load_hub_dataset、nanochat/dataset.py::_split_paths|test_offline_preflight.py::test_offline_task_cache_checks_identity_and_missing_shards|通过|缺片拒绝，原本无清单的目录不可追溯历史缺片|
|D 数据采样概率异常|已设门槛|nanochat/training_routes/fairness.py::FairSampler.choose|test_training_fairness.py::test_weighted_coverage_resume_and_zero_weight|通过|按来源计数，无放回轮次另查|
|D 极端采样权重|已修复|nanochat/training_routes/fairness.py::checked_weight_total|test_text_integrity.py::test_task_resolution_before_draw|通过|拒绝正任务概率塌缩、非有限和溢出|
|D 采样索引越界|已修复非法 rank|nanochat/training_routes/fairness.py::FairSampler.index|test_training_fairness.py::test_distributed_fair_pass、test_text_integrity.py::test_task_resolution_before_draw|通过|空源、非法进程数与 rank 在推进前拒绝|
|D Tokenizer Unicode 损失|样例未见|nanochat/tokenizer.py::RustBPETokenizer.encode|test_tokenizer.py::test_encoder_preserves_unicode_and_literal_control_markers|通过|普通文本与特殊标记区分，未穷尽所有码点|
|D Hugging Face 下载中断|部分防护|tasks/common.py::load_hub_dataset|test_offline_preflight.py::test_online_task_download_commits_manifest_after_shards|通过模拟|网络替身验证晚发布，未在线断网|
|D 断点续传错误|部分覆盖|tasks/common.py::load_hub_dataset、nanochat/dataloader.py::tokenizing_distributed_data_loader_with_state_bos_bestfit|test_offline_preflight.py::test_download_publishes_complete_file_and_discards_failed_stage、test_dataloader_resume.py::test_resume_replays_current_batch_and_following_batches|通过|覆盖整片重试和训练游标，未验 HTTP Range|
|D 非法记录导致整批任务崩溃|分路径处理|tasks/lccc.py::classify_lccc_turns、nanochat/training_routes/admission.py::parse_training_row|test_tasks.py::test_lccc_decisions_trace_tail_trim_and_rejections、test_text_lifecycle.py::test_stage_and_audit_reject_ambiguous_json|通过|结构判定可追溯。正式阶段非法 JSONL 停机，禁止污染后续训练|
|E 部分写入|有保护|`nanochat/checkpoint_manager.py::_publish_checkpoint`|`test_checkpoint_faults.py::test_process_exit_between_payload_and_commit_preserves_previous_step`|通过 CPU|强退后两份载荷可见，缺元数据不能恢复，旧步逐字节保留|
|E 原子提交|有提交边界|`nanochat/checkpoint_manager.py::_publish_checkpoint`、`finalize_base_checkpoint`|`test_checkpoint_manager.py::test_terminal_completion_is_atomic_and_preserves_step_identity`|通过 CPU|发布元数据才开放该步，终评补发保留身份，未模拟真实断电|
|E 并发覆盖|有保护|`nanochat/checkpoint_manager.py::save_checkpoint`|`test_checkpoint_faults.py::test_concurrent_saves_publish_only_one_verified_step`|通过 CPU|同一步并发发布只允许一个成功，未验证网络文件系统|
|E 临时目录残留|强退仍可能残留|`nanochat/checkpoint_manager.py::save_checkpoint`、`find_last_step`|`test_checkpoint_faults.py::test_enospc_after_preflight_preserves_previous_step_and_allows_retry`、`test_process_exit_between_payload_and_commit_preserves_previous_step`|通过 CPU|可捕获异常执行清理，硬退出不保证清理，选择器忽略未提交内容且可重试|
|E Optimizer State 丢失|有保护|`nanochat/checkpoint_manager.py::_verify_manifest_files`、`load_optimizer_checkpoint`|`test_checkpoint_faults.py::test_missing_rank_shard_falls_back_only_for_automatic_resume`|通过 CPU|缺片显式拒绝，自动模式可选择完整旧步，真实四步轨迹另比完整优化器|
|E Scheduler State 丢失|所测 BASE 未见|`scripts/base_train.py::get_lr_multiplier`、`get_muon_momentum`、`get_weight_decay`|`test_base_four_step_resume.py::test_base_four_updates_match_two_plus_two`|通过 CPU|保存步数、策略和组初始值重算，无独立 scheduler，核对全部参数组|
|E RNG State 丢失|本次修复 CP1、CP2|`nanochat/base_rng.py::capture_base_rng`、`validate_base_rng`、`restore_base_rng`|`test_base_four_step_resume.py::test_base_four_updates_match_two_plus_two`、`test_checkpoint_faults.py::test_base_rng_corruption_is_rejected_before_optimizer_restore`|通过 CPU|Python、NumPy、Torch 逐步一致，坏状态、缺 rank 提早拒绝，未断言 GPU 精确性|
|E Data Sampler 状态丢失|所测 BASE 未见|`nanochat/dataloader.py::_shuffled_document_batches`、`tokenizing_distributed_data_loader_with_state_bos_bestfit`|`test_dataloader_resume.py::test_resume_replays_current_batch_and_following_batches`|通过 CPU|恢复预取游标、文档缓存及采样顺序，实训另比八个微批|
|E 旧版 Checkpoint 兼容|有限兼容|`nanochat/checkpoint_manager.py::migrate_legacy_checkpoint`、`_verify_v1_or_legacy_files`|`test_checkpoint_manager.py::test_v1_remains_readable_but_is_marked_without_content_hash`、`test_migration_validates_legacy_fingerprint_and_carries_optimizer_shards`|通过 CPU|旧格式无新哈希保证，旧 Torch 单套 RNG 无法重建历史 Python 和 NumPy 随机数|
|E Tokenizer 身份错误|有验证|`nanochat/checkpoint_manager.py::_verify_bound_tokenizer_snapshot`、`_load_bound_tokenizer`|`test_checkpoint_manager.py::test_weights_reject_compatible_size_with_different_tokenizer`|通过 CPU|同词表大小不足以证明同一编码，需校验快照身份|
|E Loss Normalization 契约变化|本次修复 CP5|`nanochat/checkpoint_manager.py::_check_state_rank_alignment`、`scripts/chat_sft.py` 387–392|`test_checkpoint_faults.py::test_base_target_weighting_contract_is_required_for_exact_resume`|通过 CPU|明确冲突时不能续训，历史缺字段沿用默认值，SFT 另核对版本、模式和区域权重|
|E 多 Rank 保存不一致|本次修复 CP3、CP4|`nanochat/checkpoint_manager.py::save_checkpoint`|`test_checkpoint_faults.py::test_rank_preflight_and_abrupt_exit_do_not_publish`|通过 Gloo|错 rank、步数、分词器标志和优化器结构共同拒绝，强退不发布，NCCL 未验|
|F Collective 顺序不一致|已设预检|`nanochat/training_routes/parallel.py::StageGroup.sync_gradients`|`test_optimization_audit_regressions.py::test_stage_gradient_preflight_is_collective`|通过 Gloo|一端缺梯度双方同步失败，修正后可重试|
|F Rank 梯度不一致|部分覆盖|`nanochat/optim.py::_reduce_adamw`、`_reduce_muon`|`test_optimizer_gradient_policy.py::test_two_rank_global_norm_clip_and_preupdate_rejection`|通过 Gloo|两端输入不同，核对全局范数及裁剪|
|F grad=None 处理|已拦截|`nanochat/optim.py::_validate_step_inputs`|`test_optimizer_gradient_policy.py::test_new_group_rechecks_layout_and_each_step_checks_dynamic_values`|通过 CPU|缺项先失败，不能部分更新|
|F NCCL 死锁|未排除|`nanochat/optim.py::step`、`nanochat/training_routes/parallel.py::StageGroup.sync_gradients`|Gloo 双进程故障注入仅可作旁证|未验证|需真实多 GPU 模拟异步错误、rank 强退和超时|
|F ReduceScatter|部分覆盖|`nanochat/optim.py::_reduce_adamw`、`_reduce_muon`|`test_optimizer_gradient_policy.py::test_two_rank_global_norm_clip_and_preupdate_rejection`|通过 Gloo|检查分片及补齐行，NCCL AVG 未验|
|F AllGather|部分覆盖|`nanochat/optim.py::_finish_gathers`|`test_expert_upgrade.py::test_native_muon_equivalence`|通过|原生专家分片拼合后的权重需对齐稠密参考|
|F AllReduce|部分覆盖|`nanochat/optim.py::_reduce_adamw`、`_check_and_clip_reduced_gradients`|`test_optimizer_gradient_policy.py::test_two_rank_global_norm_clip_and_preupdate_rejection`|通过 Gloo|小参数复制与全局范数不能重复计数|
|F Optimizer Sharding|部分覆盖|`nanochat/optim.py::MuonAdamW.load_state_dict`|`test_chat_rl_checkpoint.py::test_two_rank_rl_checkpoint_publishes_and_restores_optimizer_and_cursor`|通过|验证每 rank 恢复，未覆盖跨 world size 迁移|
|F Checkpoint Sharding|有校验|`nanochat/checkpoint_manager.py::_verify_manifest_files`|`test_checkpoint_faults.py::test_missing_rank_shard_falls_back_only_for_automatic_resume`|通过|显式指定缺片不得自动退回旧步|
|F Rank 异常退出|未完全解决|`nanochat/checkpoint_manager.py::save_checkpoint`|`test_checkpoint_faults.py::test_one_rank_write_failure_is_reported_to_all_ranks_without_publication`|通过|可捕获写入异常不等于进程强退出，后者另验|
|F 单 Rank 预检失败导致其他 Rank 等待|有预检投票|`nanochat/optim.py::_validate_step_inputs`|`test_optimizer_gradient_policy.py::test_two_rank_global_norm_clip_and_preupdate_rejection`|通过 Gloo|先汇总错误，再启动梯度集合通信|
|G Top-K 并列值|已有保护|`nanochat/engine.py::sample_next_token`|`test_engine.py::test_top_k_keeps_all_cutoff_ties`、`test_stochastic_top_k_keeps_seeded_ties_and_masked_candidates`|通过|保留阈值全部并列项，候选可多于 k|
|G Top-P 边界|本轮已补|nanochat/engine.py::sample_next_token、Engine.generate_steps、scripts/chat_cli.py::main|test_nucleus_sampling.py::test_nucleus_prefix_and_seed、test_invalid_before_forward|通过 CPU、CUDA|稳定并列、概率临界、单元素、保留首项、全策略审计拒绝截断。默认 p=1 与旧轨迹一致|
|G 极低温度|已有保护|`nanochat/engine.py::sample_next_token`|`test_engine.py::test_low_and_high_temperature_keeps_ties_and_masked_probabilities_valid`、`test_temperature_outside_normal_fp32_range_is_rejected`|通过|零温贪心，正温使用 FP32，拒绝超出正常范围的温度|
|G 上下文越界|已有保护|`nanochat/gpt.py::GPT.forward`、`nanochat/engine.py::Engine.generate_steps`|`test_kv_cache_gpt.py::test_rope_overflow_keeps_cache_unchanged`、`test_cached_forward_capacity_overflow_keeps_state_unchanged`|通过|越界前拒绝，复核游标和缓存内容未变|
|G KV Cache 未写入位置 NaN|对照未复现|`nanochat/flash_attention.py::flash_attn_with_kvcache`|`test_kv_cache_gpt.py::make_cache` 加 NaN 注入，4+1 分段|通过 CPU|将 K、V 全部预填 NaN，尾部仍为 NaN，输出有限，较整段最大绝对差 2.79e-9。未做 CUDA 尾部注入|
|G Paged KV 生命周期|未接入分页|`nanochat/engine.py::KVCache`、`nanochat/continuous_batch.py::ContinuousBatch._cache`|`test_continuous_batch.py::test_continuous_batch_matches_separate_requests_and_releases_slots`|通过连续缓存|按请求分配连续张量，未见页池、引用计数或换页回收，分页生命周期未验|
|G Copy-on-Write|未接入写时复制|`nanochat/engine.py::KVCache.prefill`|`test_kv_cache_gpt.py::test_scoped_prefix_reuse` 加双行复制后覆写第 0 行|通过 CPU|采用直接复制，写入 NaN 后第 1 行与源前缀仍有限，不能外推到共享页|
|G Continuous Batching 空转|已有保护|`scripts/chat_serve.py::_Worker.run`、`nanochat/continuous_batch.py::ContinuousBatch.tick`|`test_continuous_batch.py::test_streaming_http_entry_point`、`test_continuous_batch_matches_separate_requests_and_releases_slots`|通过 CPU|空闲时等待队列至多 50ms，无请求不 tick。未量化长期空闲 CPU 消耗|
|G EOS 统计错误|已有保护|`nanochat/engine.py::Engine.generate_steps`、`eval/loss_eval.py::evaluate_sft_metrics`|`test_engine.py::test_early_ended_candidate_freezes_while_other_continues`、`test_loss_eval.py::test_sft_stop_accuracy_reduces_only_eos_rows`|通过 CPU|各候选单独结束，停止准确率只统计目标 EOS 行|
|G Pass@k 候选数量错误|已复现并修复|`scripts/chat_rl.py:315–321,744–775`、`eval/gsm8k.py::run_gsm8k_eval`、`eval/chat_eval.py::run_generative_eval`|`test_chat_eval_report.py::test_evaluators_reject_incorrect_candidate_count`|通过 CPU|请求 2 个只返回 1 个曾按成功计分。现拒绝 0、1、3 个候选，正常 3 个请求返回 3 个，按前 k 个是否有命中计数|
|G BPB NaN|已有保护|`eval/loss_eval.py::evaluate_bpb`|`test_loss_eval.py::test_bpb_ignores_nonfinite_unscored_loss_but_rejects_scored_loss`|通过 CPU|未计分位置 NaN 隔离，计分位置非有限显式拒绝|
|G BPB 累积溢出|对照未复现|`eval/loss_eval.py::evaluate_bpb`|`test_loss_eval.py::_ConstantLossModel` 替换为三个 3e38 的 FP32 损失|通过 CPU|按 FP64 求和、int64 计字节，三字节输出 4.32808513e38，超过 FP32 最大有限值仍与参考一致|
|G 非连续 Tensor 兼容性|已有保护|`eval/loss_eval.py::evaluate_bpb`、`eval/core_eval.py::forward_model`|`test_loss_eval.py::test_bpb_accepts_noncontiguous_targets_and_token_losses`|通过 CPU|BPB 使用转置标签和非连续损失，CORE 的 logits 展平使用 reshape|
|G 评测输出污染训练目录|链接覆盖已复现并修复|`eval/base_eval.py::main`、`eval/chat_eval.py:457–462`|`test_chat_eval_report.py::test_core_replaces_report_without_modifying_linked_checkpoint`|通过 CPU|默认路径分离。原同名 CORE CSV 链接到模拟训练文件时截断目标。改为同目录原子替换，保留固定文件名，格式化异常保留旧报告。并发写入仍以后发布者为准|
|H Warmup 错误|所测曲线未见|`scripts/chat_sft_core.py::lr_multiplier`、`nanochat/training_routes/decay.py::base_lr_multiplier`|`test_chat_sft_core.py::test_warmup_keeps_first_update_and_never_exceeds_peak`|通过 CPU|SFT 预热首步非零且限制峰值，极小更新能否改变低精度权重另验|
|H Cosine Decay 错误|所测端点未见|`nanochat/training_routes/decay.py::base_lr_multiplier`、`decay_fraction`|`test_training_config.py::test_base_lr_reaches_final_fraction_on_last_update`|通过 CPU|1、2、10、100 步分别验证终值，多步另检查峰值|
|H Scheduler 恢复错误|所测 BASE 未见|`scripts/base_train.py::get_lr_multiplier` 与冻结参数检查|`test_base_four_step_resume.py::test_base_four_updates_match_two_plus_two`、`test_base_failed_resume_preserves_committed_steps`|通过 CPU|第 3、4 步倍率 0.525、0.05，恢复附带冲突预热参数时拒绝|
|H 过早停止|有资格检查|`scripts/chat_sft_core.py::advance_early_stopping`|`test_sft_early_stopping.py::test_early_stopping_counts_only_qualified_unique_evaluations`、`test_resume_one_eligible_check_before_stop`|通过 CPU|重复评测、任务覆盖不足不消耗耐心，恢复保留已有计数|
|H 最终验证错误增加 Early Stopping 计数|本次修复 CP6|`scripts/chat_sft_core.py::advance_early_stopping`|`test_sft_early_stopping.py::test_final_evaluation_never_consumes_patience_but_can_improve`|通过 CPU|终评不因未改善增加坏评次数，仍可选为最优|
|H Token Budget 超额|所测 BASE 未见|`scripts/base_train.py::resolve_training_horizon`、`nanochat/training_config.py::flops_budget_steps`|`test_training_config.py::test_flops_budget_never_rounds_up`、`test_base_four_step_resume.py::test_base_four_updates_match_two_plus_two`|通过 CPU|按整步向下取预算，实训输入 64 Token、有效监督 42，二者口径不同|
|H 学习率重复更新|所测 BASE 未见|`scripts/base_train.py::get_lr_multiplier` 与成功更新事件|`test_base_four_step_resume.py::test_base_four_updates_match_two_plus_two`|通过 CPU|每个成功步只写一次轨迹，8 组 LR 连续与中断恢复相同，未测真实 CUDA 溢出重试|
|H 学习率提前归零|已修复离散全零|`scripts/training_cli.py::validate_base_lr`|`test_text_integrity.py::test_sampled_lr_grid`|通过 CPU|检查实际离散更新点，拦截整程零或 FP32 舍入全零，不禁止有意的零端点或旧版调度|
|H 正常结束误判为提前停止|本次修复 CP6|`scripts/chat_sft.py` 1774–1782、2354–2356|`test_sft_early_stopping.py::test_final_validation_cannot_turn_a_completed_schedule_into_early_stop`|通过 CPU|实训固定一步及单例有限 epoch 标为 complete，两步计划耐心耗尽于第 1 步仍为 early_stopped|
|I Attention 后端静默回退|有保护|`nanochat/flash_attention.py::resolve_attention_backend`|`test_attention_fallback.py::test_auto_selects_once_and_never_retries`|通过|后端选定后失败不得自动重试其他实现|
|I FA2 架构不兼容|有预检|`nanochat/flash_attention.py::_check_backend`、`preflight_attention_backend`|`test_attention_fallback.py::test_unsupported_dtype_rejects_explicit_fa2`|通过|不同代际真卡需各自验证|
|I GQA 维度假设错误|有数值参考|`nanochat/flash_attention.py::_sdpa_attention`|`test_gqa_fp64_reference.py::test_decoder_fp64`|通过|不同 KV 头数与布局分别对照|
|I Chunked Loss 更新不一致|部分覆盖|`nanochat/training_routes/chunked_loss.py::projected_loss`|`test_training_routes.py::test_gradients`|通过|覆盖损失和全部梯度。不能据此宣称所有优化器多步等价|
|I QKV Fusion 更新不一致|专项证据不足|`nanochat/gpt.py::GPT.setup_optimizer` GDN QKV 分组|`test_muon_gdn.py::test_only_gdn_qkv_is_split_and_resume_checks_layout`|通过分组，融合未验|分块形状与恢复检查通过，未证明融合和分离的全部多步更新一致|
|I BF16 权重重复转换|存在显式转换|`nanochat/attention_common.py::Linear.forward`|`test_optimizer_numeric_audit.py::test_four_step_model_precision`|数值通过，性能未验|每次投影按激活 dtype 转权重，需 profiler 证明实际拷贝与成本|
|I 性能回归|未排除|`nanochat/optim.py::_validate_step_inputs`|`test_optimizer_gradient_policy.py::test_single_rank_norm_and_clip_use_one_scalar_read`|同步检查通过，性能未验|保留原单标量读取，缺同硬件稳态对比|
|I Muon 正交化参考验证缺失|本次补齐 CPU 对照|`nanochat/optim.py::muon_step_fused`|`test_optimizer_numeric_audit.py::test_muon_spectrum_momentum_and_four_updates`|通过 CPU|FP64 奇异值多项式独立对照，5 步 BF16 秩一误差达 20.93%|
|I FP32 参考计算与低精度实现偏差|存在精度差|`nanochat/gpt.py::GPT.forward`、`nanochat/optim.py::step`|`test_optimizer_numeric_audit.py::test_four_step_model_precision`|复现 CPU|第四步 BF16 A 相对 FP32 参数差约 16.16%，不可宣称等价|
|新 01 候选复用绕过身份校验|已修复|scripts/training_cycle.py::run_cycle|test_text_integrity.py::test_strict_restart_rechecks_pool|通过|最佳项、末次晋级、候选身份一致才返回|
|新 02 完成前可替换训练清单|已修复新入口|eval/strict.py::check_split|test_text_integrity.py::test_filtered_view_is_immutable|通过|新计划绑定清单摘要，手工旧包需另验来源|
|新 03 自定义 LR 网格跳过唯一正峰|已修复|scripts/training_cli.py::validate_base_lr|test_text_integrity.py::test_sampled_lr_grid|通过|两步采不到中间峰会在更新前失败|
|新 04 索引和 MID 丢失原学习率|已修复|nanochat/training_routes/decay.py::base_optimizer_lineage、scripts/chat_sft.py 初始化|test_text_integrity.py::test_indexer_and_cpt_keep_base_peaks_only、test_text_curriculum_smoke.py::test_from_raw_text_to_preferences|通过|新谱系全组核对，旧中间件无来源时保持旧初始化|
|新 05 Qwen4 提示缺少源核对|已修复内置及新包|scripts/qwen4_teacher.py::check_pack|test_qwen4_teacher.py::test_local_teacher_verified_publication_and_reuse|通过|核对源 SHA 和逐条对应，旧外部无源包受限|
|新 06 KV 预检空报告错误|已修复|nanochat/flash_attention.py::preflight_attention_backend|test_attention_fallback.py::test_preflight_populates_empty_report_without_changing_rng|通过相关用例|缺少 checks 列表时正确初始化|
|新 07 β 在 FP32 舍入为 1|已修复|nanochat/optim.py::_coefficient_error|test_optimizer_numeric_audit.py::test_invalid_fp32_adam_coefficients_rejected_before_mutation|通过|预检失败不得改组状态|
|新 08 参数组重复|已修复|nanochat/optim.py::_validate_step_inputs|test_optimizer_numeric_audit.py::test_group_coverage_and_duplicate_defense|通过|同一参数只更新一次|
|新 09 非法步号和优化器格式|已修复|nanochat/checkpoint_manager.py::save_checkpoint|test_checkpoint_faults.py::test_invalid_state_cannot_publish_an_unloadable_step|通过|禁止出现不可读提交|
|新 10 半精度原始 logits 的 CE 溢出|已修复|nanochat/gpt.py::_supervised_cross_entropy|test_raw_logits_precision.py::test_raw_loss_uses_float_reduction|通过|低精度提升归约，原始生成接口不变|
|新 11 SFT 终评误报早停|已修复|scripts/chat_sft_core.py::advance_early_stopping|test_sft_early_stopping.py::test_final_validation_cannot_turn_a_completed_schedule_into_early_stop|通过|步数耗尽、有限 epoch、真实提前停止分开|
|新 12 输出链接覆盖训练文件|已修复|eval/base_eval.py::main|test_chat_eval_report.py::test_core_replaces_report_without_modifying_linked_checkpoint|通过|符号和硬链接目标保持不变|
|新 13 生成器实返数与要求不符|已修复|eval/chat_eval.py::run_generative_eval、eval/gsm8k.py::run_gsm8k_eval|test_chat_eval_report.py::test_evaluators_reject_incorrect_candidate_count|通过|少返和多返都停止评分|
