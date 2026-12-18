# 非 LLM 逻辑清单

审计日期 2026-12-16。行号基于本次工作树，包含未跟踪源码。下表按可影响答案的功能分组。文末索引列出文件、函数和调用行。表内“模型”指该步是否需要模型，“直答”指能否算出或读出答案，“训练”含数据制作、奖励和训练中验证，“推理”指能否影响生成上下文或展示。“绕过”区分实际替算、标签能力和泄漏风险。调用条件与输入输出合列。

|文件、函数及行号|触发路径、输入 → 输出|模型|直答|训练|推理|绕过|
|---|---|---|---|---|---|---|
|nanochat/tokenizer.py SPLIT_PATTERN 49、train_from_iterator 238、encode 470、decode 502|训练分词器时按单个 Unicode 数字切分，运行时快照把文本与 ID 互转。单个字符不保证只有一个 BPE ID|否|否|是|是|否|
|nanochat/chat_protocol.py render_supervised_conversation 159、render_for_completion 266、render_next_turn 287|SFT 角色、工具输出及分段 → 序列和掩码。生成去掉末轮 assistant 后追加开始符，保留更早历史|否|否|是|是|历史可泄漏|
|nanochat/reasoning/protocol.py condition_prompt 24、structured_answer_mode 37、parse_completion 81|模式 → 固定格式指令，模型文本 → 分段、最终文本或格式错误|否|否|是|是|否|
|nanochat/calculator.py _arithmetic 32、use_calculator 43–67|Engine 传入表达式 → 正则清理分组逗号、AST 白名单算术或字面字符串 count → 数值或 None|否|是|RL 可用|工具开启|是|
|nanochat/engine.py _advance_calculator 237–274、generate_steps 310–440、generate_batch 474|样本发起并结束工具段、表达式有效且预算充足 → 结果封装入队，后续强制 token 掩码为 0|触发需要|是|RL 可用|工具开启|是|
|nanochat/assistant_response.py _consume 97、close 132、parse_generation_metadata 171|流或批记录 → 来源、显示文本、历史和工具事件，关闭工具时拒绝非采样来源|否|否|验证|是|历史可携结果|
|scripts/chat_cli.py main 54–152|用户 → 条件提示 → Engine → 解析。普通文本模式正文为空且有成功事件时直接打印结果|触发需要|是|否|工具开启|是|
|nanochat/generation_config.py GenerationConfig 35、resolve_generation_config 131|文件与命令行 → 实际工具权限和采样参数|否|否|否|是|控制开关|
|nanochat/gpt.py forward 603、generate 748，nanochat/engine.py KVCache 40–139、sample_next_token 141|前缀与权重 → logits → 采样。KV 保存当前序列状态|是|依赖模型|是|是|否|
|data/verifiable_tasks.py answer_for 48、generate_split 61、load_split 152|任务名与操作数 → 复制首项、取第二项或三位数加法 → SFT 标签及校验|否|是|是|否|仅标签|
|data/reasoning_corpus.py _purchase 68、_addition 108、_digit_workflow 125、_ordinary 174、_finish_row 219|随机事实与路由 → 采购、纠错、加法、ASCII 数字抽取、切片反转去前导零、加减、回执复制 → 教师步骤和答案|否|是|是|否|仅标签|
|data/arithmetic_corpus.py read_tables 38、make_case 81|源表操作数 → 正则检查整数、复算四则、生成 A/B/C 监督|否|是|是|否|仅标签|
|nanochat/reasoning/arithmetic.py exact_divide 11、integer_answer 17、plan_for 29、derivation 33、verification_value 68|操作名字典及整数 → 整除、结果、策略、步骤、逆运算|否|是|是|否|仅标签和校验|
|nanochat/reasoning/verifier.py _digits 30、_reverse_int 39、_compute 50、_polynomial 74、_oracle 96、format_answer 132、_evaluate_step 170、score_completion 359|事实和目标 → 独立求解、符号化和步骤复算 → 对比生成文本并报告结果|否|是|教师校验|否|若接入可替算|
|data/reasoning_corpus.py _check_row 451、load_split 518|散列匹配的记录 → 模式、来源、身份、教师答案校验。评测先关闭教师计算，生成后完整重验|否|是|是|否|无回写|
|scripts/reasoning_eval.py evaluate_cases 95、_score_response 59|用本轮用户和自身历史生成 → 延迟调用评分器 → 指标|生成需要|评分能|验证|是|原 gold 历史已禁|
|scripts/reasoning_run.py run_module 88、evaluate 158、train 195、score_test 275，scripts/arithmetic_run.py check_tokenizer 45、_run 170|配置和语料 → 预检、子进程训练与评测、汇总。测试行不作为模型答案参数|子任务需要|否|是|调度|否|
|scripts/addition2_4060.py split 15–21、main 25、evaluate 51–61|双位加法预计算 x+y → 训练标签或验证比较。提示调用复用 addition_4060.generate，生成后才比对|标签无需|是|是|模型生成|仅标签|
|scripts/addition_4060.py generate 14、main 27、61–75|加法样本 → str(a+b) 标签和训练后同题匹配|标签无需|是|是|同题生成|记忆风险|
|tasks/gsm8k.py extract_answer 23、get_example 53、evaluate 88、reward 114|解析 <<…>> 工具段及 #### 后数字 → 监督文本、比较和奖励|否|读取|是|否|仅标签|
|scripts/chat_sft.py packed_answer_mask 980–1005、scripts/chat_sft_offline.py 语料加载|参考答案提取 → 监督位置、离线数据可用性|否|读取|是|否|否|
|scripts/chat_rl.py get_batch 312、run_gsm8k_eval 374，scripts/chat_rl_rollout.py 18–27|生成 → 训练题奖励和优势或独立验证分数。采样掩码区分强制内容|是|奖励读取|是|rollout|工具可替算|
|tasks/humaneval.py evaluate 80–106、nanochat/execution.py execute_code 74–112|完成代码和测试 → Python 子进程执行 → 成功标志与输出，评测只取通过状态|否|不返回答案|评测|否|执行风险|
|tasks/common.py render_mc 247、tasks/arc.py get_example 23、evaluate 42、tasks/mmlu.py get_example 28、evaluate 49|题目选项及数据标签 → 字母和正确性|否|读取|是|选项可见|不代选|
|scripts/chat_eval.py run_generative_eval 120、run_categorical_eval 236、run_chat_eval 336|任务路由 → 生成后评分或选项 logits 限定选择 → 准确率|是|依赖模型|验证|是|受限选择|
|nanochat/core_eval.py render_prompts_mc 19、render_prompts_schema 38、render_prompts_lm 58、evaluate_example 181，scripts/base_eval.py evaluate_core 103|候选或目标续写 → 前向似然与指标。已禁同池带标注示例|是|读取候选|验证|非自由生成|原示例泄漏风险|
|nanochat/fixed_eval.py collect_generation 73、case_groups 218、score_completion 378、score_case 403，scripts/fixed_eval.py main 211–240|套件 → 自生成历史 → 冻结预测 → 精确、数值或文本归一比较|评分无需|读取|否|是|原 gold 已禁|
|nanochat/context_eval.py _record_for 25、_render 54、build_probe 73、score_probe 192，scripts/context_eval.py main 188|种子 → 号码、姓名、字符串等目标记录写入题干 → 模型查找 → 比较|构题无需|是|否|题干|显式检索题|
|scripts/precision_compare.py _paired_generation 131、run 约300|独立提示 → 贪心生成 → 独立教师强制 BPB。跳过含参考助手历史的题|是|读取|否|是|旧历史风险|
|scripts/base_eval.py main 323、331，scripts/base_train.py 1448，scripts/infer_bench.py bench_generate 132，docs/audit_20261215/probe.py 78、127|样例或基准 → Engine。未显式关工具的请求继承工具默认值|是|工具能|部分|示例|工具可替算|

## 其余确定性逻辑

- eval 下 JSONL 是静态题库和标签。tasks/lccc.py、smoltalk.py 读取已有对话。数据清洗、去重、分桶、曝光散列、Parquet 与 token 缓存不接收聊天请求。未发现从这些缓存按用户问题返回 completion 的链。
- nanochat/flash_attention.py:228 启动隔离探测，run_identity.py:136 查询 Git，checkpoint_manager.py:461 与 tokenizer.py:297 加载权重或可信旧格式。它们需要可信环境，均无按题求解分支。runs 脚本与训练预检负责启动、配置、日志及实验控制。
- 其余索引项含优化器、损失、数值精度、统计、硬件、报告、数据审计、测试桩和开发分析。对这些项未识别生产直答链。测试里的固定 token 与字典只在测试或探针中构造输入。索引没有把每一个加减运算都当成答案生成。

## 文件与调用点索引

范围为 git ls-files -co --exclude-standard。Python 按 AST 列定义起始行及敏感调用行，Shell 列非注释行，Notebook 列代码单元。其他文件按路径登记。索引是静态候选，同名函数可能误报，实际用途见专项判定。

共 326 个路径，其中 220 个 Python 文件。

- `.claude/skills/read-arxiv-paper/SKILL.md`
- `.gitignore`
- `.python-version`
- `CALL_CHAIN_AUDIT.md`
- `LICENSE`
- `MODEL_BYPASS_AUDIT.md`
- `NON_LLM_CODE_INVENTORY.md`
- `PURE_LLM_MODE_DESIGN.md`
- `README.md`
- `TEST_REPORT.md`
### data/__init__.py

定义 `模块级`

### data/arithmetic_corpus.py

定义 `_unique_fields:31, read_tables:38, _phrase:77, make_case:81, publish:114, main:155`

调用 `read_tables → integer_answer:65, make_case → integer_answer:85`

### data/cli.py

定义 `_positive_int:30, _load_config:37, _input_config:45, _source_info:75, _inspect:84, _validate:111, main:143`

- `data/data_auditor/README.md`
### data/data_auditor/__init__.py

定义 `模块级`

### data/data_auditor/audit.py

定义 `load_sources:49, _protect_inputs:81, _validate_source:115, _evaluate:127, _record_source_error:161, _publish_reports:181, run_audit:197, _audit_source:243, capture_file_metadata:263, main:347`

调用 `_evaluate → rule.evaluate:129`

### data/data_auditor/auditor/__init__.py

定义 `模块级`

### data/data_auditor/auditor/audit_results.py

定义 `__init__:13, __enter__:21, __exit__:31, _append:41, write:49, write_record_error:71, flush:98`

### data/data_auditor/auditor/statistics.py

定义 `_rate:29, __init__:36, register_source:56, record_read:59, record_read_error:62, record_normalization_failure:67, record_source_error:70, record_encoding:84, add_elapsed:105, record_sample:108, _record_length:145, _record_signals:160, _signal_totals:179, to_dict:184, _atomic_output:265, write_statistics:276, write_report:282, add_sheet:289`

### data/data_auditor/data_reader/__init__.py

定义 `模块级`

### data/data_auditor/data_reader/loader.py

定义 `iter_records:37, _resolve:94, _source_paths:101, _raise_walk_error:123, _encoding_option:127, _encoding_metadata:141`

### data/data_auditor/data_reader/normalizer.py

定义 `validate_normalizer_config:33, normalize_record:38, _normalize_messages:105, _message:133, _string_mapping:166, _normalizer_config:176, _fields:191, _lookup:210`

### data/data_auditor/data_reader/readers/__init__.py

定义 `has_undecoded_bytes:17`

### data/data_auditor/data_reader/readers/csv_reader.py

定义 `_read_row:15, read_csv:27, _valid_names:82, _character_option:86`

### data/data_auditor/data_reader/readers/json_reader.py

定义 `read_json:9, __setitem__:69, __init__:78, read:82, _build_item:101, _value_events:115, _array_values:131`

### data/data_auditor/data_reader/readers/jsonl_reader.py

定义 `_reject_nonfinite_number:10, _unique_fields:14, read_jsonl:21`

### data/data_auditor/data_reader/readers/parquet_reader.py

定义 `read_parquet:9`

### data/data_auditor/data_reader/readers/txt_reader.py

定义 `read_txt:11, _separated_records:33`

### data/data_auditor/data_reader/schemas.py

定义 `sample_id:31, success:58`

- `data/data_auditor/outputs/.gitignore`
- `data/data_auditor/requirements.txt`
### data/data_auditor/rules/__init__.py

定义 `模块级`

### data/data_auditor/rules/common/__init__.py

定义 `模块级`

### data/data_auditor/rules/multi/__init__.py

定义 `模块级`

### data/data_auditor/rules/single/__init__.py

定义 `模块级`

- `data/data_auditor/sources.yaml`
### data/data_auditor/tests/test_audit.py

定义 `write_config:15, test_runs_multiple_sources_once_without_rules:21, observe_records:35, test_cli_keeps_processing_after_source_and_record_errors:57, test_rejects_output_that_could_replace_source:96, test_duplicate_source_ids_are_rejected:109, test_invalid_field_mapping_is_a_source_error:118, test_empty_file_reports_auto_encoding_without_counting_sample:132, test_self_referential_source_path_does_not_stop_other_sources:144, test_rejects_report_used_via_source_directory_symlink:156, test_report_generation_failure_keeps_previous_results:172, fail_to_write_report:178`

调用 `test_cli_keeps_processing_after_source_and_record_errors → subprocess.run:70`

### data/data_auditor/tests/test_normalizer.py

定义 `_normalize:7, test_qa_prompt_and_explicit_mapping_share_the_standard_shape:12, test_normalizes_multi_turn_messages_in_original_order_and_retains_role_metadata:38, test_distinguishes_role_and_text_states_with_unknown_boundary:64, test_missing_reply_is_marked_and_configured_sample_type_is_retained:84, test_raw_plain_text_keeps_whitespace_and_marks_role_missing:91, test_unmappable_sample_retains_raw_and_explicit_failure:99, test_explicit_message_mapping_precedes_generic_mapping:109, test_explicit_qa_fields_define_roles_and_keep_raw_sample_id_internal:117, test_rejects_invalid_normalizer_configuration:132`

### data/data_auditor/tests/test_readers.py

定义 `_records:13, test_json_streams_nested_records_and_validates_trailing_content:18, test_json_single_object_array_layout_empty_and_missing_path:36, test_jsonl_recovers_from_bad_lines_and_reports_auto_confidence:57, test_json_formats_preserve_escaped_code_points_and_reject_duplicate_fields:75, test_json_stream_preserves_lone_escaped_surrogates:88, test_json_iteration_can_stop_without_reading_the_remaining_document:96, test_txt_preserves_ordinals_blank_lines_and_each_newline_kind:108, test_txt_preserves_bom_and_separators_across_read_boundary:122, test_csv_preserves_multiline_cells_and_reports_physical_start:136, test_csv_keeps_long_fields_and_restores_the_global_field_limit:150, test_csv_custom_columns_and_non_utf8_encoding:162, test_parquet_projects_columns_preserves_types_and_uses_configured_batches:175, observe_batches:189, test_directory_resolves_from_project_and_reports_invalid_paths:210, test_reports_empty_file_encoding_and_rejects_protected_symlink:230`

### data/data_auditor/tests/test_rules.py

定义 `make_config:12, test_only_registered_applicable_rules_run_once:21, stub:31, evaluate:32, test_rule_exception_respects_error_policy:53, fail:61, pass_example:64`

### data/data_auditor/tests/test_statistics.py

定义 `_sample:13, _finding:26, test_aggregate_counts_and_denominators:46, test_write_statistics_and_excel_with_empty_rules:103, test_findings_are_redacted_and_append_complete_lines:133`

### data/dataset_reader.py

定义 `detect_format:38, iter_records:50, _read_file:86, _select_encoding:111, _text_fields:128, _valid_names:142, _field:150, _normalize_record:160, _select_sheet:183, _read_excel:191, _xls_values:232, _excel_items:251`

- `data/parquet/README.md`
### data/parquet/__init__.py

定义 `模块级`

### data/parquet/convert_to_parquet.py

定义 `_resolve_path:83, _directory_sources:89, _split_source_path:102, _iter_source_files:122, _validate_source_formats:167, _split_boundaries:178, _plan_datasets:191, iter_dataset_sources:256, _source_fingerprint_for_plan:263, _conversion_fingerprint:269, __init__:286, __enter__:297, __exit__:300, add:307, _flush:316, _close_shard:335, _choose_split:342, _convert_file:352, _drop_exact_duplicates:438, _audit_exact_duplicates:484, _finalize_dataset:560, _check_destinations:692, convert_datasets:701`

- `data/parquet/datasets.example.yaml`
### data/parquet/quality.py

定义 `sha256_bytes:29, sha256_file:33, remaining_cross_split_count:41, _character_shingles:62, _shingle_prefix:67, raw_hash:74, normalized_hash:84, source_identity:89, sample_identity:93, validate_quality_rules:97, evaluate_quality:114, verify_manifest:131, near_duplicate_review:174, near_duplicate_full_scan:257, audit_split_contamination:401, sample_quality_review:587, consider:621, summarize_quality_review_labels:691, summarize_quality:727`

### data/parquet/token_cache.py

定义 `_tokenizer_info:32, _cache_fingerprint:41, _as_u32le:53, _build_stage:66, build_token_cache:131, verify_token_cache:167, benchmark_token_cache:245`

### data/reasoning_corpus.py

定义 `_encode:29, _digest:33, normalize_prompt:37, _step:42, _structured_parts:46, teacher_completion:58, _purchase:68, _addition:108, _digit_workflow:125, _ordinary:174, _lccc_examples:181, _group_payload:204, _finish_row:219, _sample_id:239, _purchase_episode:243, generate_splits:261, _audit_splits:326, _jsonl:349, _file_record:353, write_corpus:363, publish_splits:371, _is_digest:418, load_manifest:422, _check_row:451, _validate_episode_rows:500, load_split:518, main:542`

调用 `_check_row → format_answer:480, _check_row → score_completion:495`

- `data/requirements.txt`
### data/tests/test_data_cli.py

定义 `test_cli_inspect_validate_and_convert:10, test_cli_validation_reports_bad_record:54, test_cli_reports_mixed_formats_with_dataset_name:68, test_cli_scans_explicit_directory_recursively:86, test_cli_direct_lccc_folder_keeps_preset_split_files:110`

### data/tests/test_data_converter.py

定义 `_make_presplit_dataset:10, _read_split:26, test_conversion_rejects_source_changed_during_read:31, change_source_after_first_record:44, test_presplit_dialogues_keep_splits_and_trailing_shards:59, test_exact_dedup_keeps_row_group_limit_and_checks_legacy_reuse:88, test_multiple_datasets_and_stable_unsplit_groups:115, test_failed_conversion_preserves_existing_and_hides_partial_output:143, test_recursive_split_directories_accept_jsonl_aliases_and_ignore_unsupported_files:164, test_bare_split_filenames_are_found_recursively_and_must_be_unique:186, test_recursive_split_sources_reject_overlapping_directories:200, test_recursive_dataset_rejects_mixed_formats:215, test_split_files_reject_mixed_formats_even_with_declared_format:229`

### data/tests/test_data_reader.py

定义 `test_delimited_tables_preserve_extra_fields_and_recover:11, test_json_record_path_and_dialogues:24, test_truncated_json_reports_fatal_error_after_valid_rows:38, test_line_delimited_json_continues_after_bad_record:47, test_txt_keeps_raw_line_endings_and_supports_other_encodings:55, test_parquet_reads_multiple_batches:66, test_xlsx_selects_sheet_and_preserves_cell_values:76, test_xls_reads_legacy_workbook_and_keeps_blank_fields:96`

### data/tests/test_quality_provenance.py

定义 `_write_jsonl:17, test_jaccard_prefix_filter_keeps_every_true_pair:21, test_conversion_provenance_rejections_duplicates_and_integrity:31, test_quality_rules_are_explicit_and_validated:87, test_near_duplicate_review_is_opt_in_bounded_and_does_not_remove_rows:99, test_split_audit_requires_complete_near_review_and_binds_manifest:122, test_split_audit_rejects_shared_source_group_across_explicit_splits:164, test_full_near_scan_covers_cross_split_pairs_and_closes_on_limits:179, test_exact_dedup_drop_prefers_validation_and_traces_rejections:233, test_quality_summary_measures_domain_mix_before_and_after_filtering:272, test_quality_review_is_stratified_and_requires_human_labels:297`

### data/tests/test_token_cache.py

定义 `__init__:13, to_snapshot_bytes:16, get_bos_token_id:19, get_vocab_size:22, get_encoding_versions:25, encode:28, _source_dataset:33, test_token_cache_preserves_document_ids_offsets_and_bytes:48, test_token_cache_rejects_stale_versions_and_mutated_bytes:73, test_token_cache_verify_rejects_missing_source_document:98`

### data/tests/test_verifiable_tasks.py

定义 `test_verifiable_tasks_are_reproducible_and_split_isolated:8`

调用 `test_verifiable_tasks_are_reproducible_and_split_isolated → answer_for:17`

### data/verifiable_tasks.py

定义 `_digest:43, answer_for:48, generate_split:61, entity:84, write_dataset:108, load_split:152, main:181`

调用 `generate_split → answer_for:93, write_dataset → answer_for:129, load_split → answer_for:172`

- `dev/LEADERBOARD.md`
- `dev/LOG.md`
### dev/audit_non_llm.py

定义 `visit_FunctionDef:45, visit_Call:54`

调用 `<module> → subprocess.check_output(['git', 'ls-files', '-co', '--exclude-standard', '-z']).decode().strip('\x00').split:8, <module> → subprocess.check_output(['git', 'ls-files', '-co', '--exclude-standard', '-z']).decode().strip:8, <module> → subprocess.check_output(['git', 'ls-files', '-co', '--exclude-standard', '-z']).decode:8, <module> → subprocess.check_output:8`

### dev/estimate_gpt3_core.ipynb

- 单元 2，7 行，执行候选行 []
- 单元 5，10 行，执行候选行 []
- 单元 8，32 行，执行候选行 []
- 单元 9，34 行，执行候选行 []
- 单元 10，25 行，执行候选行 []
- 单元 13，24 行，执行候选行 []
- 单元 14，17 行，执行候选行 []
- 单元 16，24 行，执行候选行 []
- 单元 18，20 行，执行候选行 []
- 单元 21，20 行，执行候选行 []
- 单元 22，8 行，执行候选行 []
- 单元 24，15 行，执行候选行 []
- 单元 26，17 行，执行候选行 []
- 单元 29，24 行，执行候选行 []
- 单元 31，30 行，执行候选行 []
- 单元 33，19 行，执行候选行 []
- 单元 36，15 行，执行候选行 []
- 单元 37，0 行，执行候选行 []

- `dev/nanochat.png`
### dev/repackage_data_reference.py

定义 `模块级`

### dev/scaling_analysis.ipynb

- 单元 1，16 行，执行候选行 []
- 单元 2，23 行，执行候选行 []
- 单元 4，34 行，执行候选行 []
- 单元 6，96 行，执行候选行 []
- 单元 7，43 行，执行候选行 []
- 单元 9，36 行，执行候选行 []
- 单元 10，0 行，执行候选行 []

- `dev/scaling_laws_jan26.png`
- `docs/PURE_LLM_IMPLEMENTATION.md`
- `docs/arithmetic/data_schema.md`
- `docs/arithmetic/experiment_design.md`
- `docs/arithmetic/implementation_report.md`
- `docs/arithmetic/smoke_test_report.md`
- `docs/arithmetic/verifier_rules.md`
- `docs/audit_20261215/acceptance.md`
- `docs/audit_20261215/audit_summary.md`
- `docs/audit_20261215/bug_report.md`
- `docs/audit_20261215/fix_plan.md`
- `docs/audit_20261215/gpu.csv`
- `docs/audit_20261215/inference_report.md`
- `docs/audit_20261215/initial.json`
- `docs/audit_20261215/metrics.json`
- `docs/audit_20261215/numerical_stability_report.md`
- `docs/audit_20261215/performance_report.md`
### docs/audit_20261215/probe.py

定义 `now:29, timing:33, evaluate:64, batch:86, norm:109, cache:128, decode:140`

调用 `evaluate → Engine(m, tok).generate_batch:78, <module> → engine.generate_batch:127`

- `docs/audit_20261215/review.sha256`
### docs/audit_20261215/test_audit.py

定义 `test_warmup_respects_peak:8, test_warmup_monotonic_near_boundary:13, test_admitted_epoch_and_reuse:18`

- `docs/audit_20261215/training_config_audit.md`
- `docs/audit_20261215/warmup.txt`
- `docs/audit_full_20261215/00_EXECUTIVE_SUMMARY.md`
- `docs/audit_full_20261215/01_REPOSITORY_MAP.md`
- `docs/audit_full_20261215/02_PIPELINE_AUDIT.md`
- `docs/audit_full_20261215/03_BUG_FINDINGS.md`
- `docs/audit_full_20261215/04_BUG_REPRODUCTION.md`
- `docs/audit_full_20261215/05_FIX_LOG.md`
- `docs/audit_full_20261215/06_TEST_RESULTS.md`
- `docs/audit_full_20261215/07_TOKENIZER_AUDIT.md`
- `docs/audit_full_20261215/08_BASE_AUDIT.md`
- `docs/audit_full_20261215/09_SFT_AUDIT.md`
- `docs/audit_full_20261215/10_RL_AUDIT.md`
- `docs/audit_full_20261215/11_OPTIMIZER_AUDIT.md`
- `docs/audit_full_20261215/12_NUMERICAL_STABILITY.md`
- `docs/audit_full_20261215/13_CHECKPOINT_AUDIT.md`
- `docs/audit_full_20261215/14_INFERENCE_KV_CACHE_AUDIT.md`
- `docs/audit_full_20261215/15_PERFORMANCE_AUDIT.md`
- `docs/audit_full_20261215/16_RESIDUAL_RISKS.md`
- `docs/audit_full_20261215/17_ACCEPTANCE_REPORT.md`
- `docs/audit_full_20261215/findings.jsonl`
- `docs/audit_full_20261215/metrics.json`
- `docs/audit_full_20261215/source.sha256`
### docs/audit_numerics_20261215/compare_kernels.py

定义 `模块级`

- `docs/audit_numerics_20261215/evidence.zip`
### docs/audit_numerics_20261215/parity_detail.py

定义 `compare:16, profile_call:49, profiler_evidence:63, base_eval:73, sft_eval:76, save:79`

### docs/audit_numerics_20261215/precision_edges.py

定义 `low_lr:16, tiny_gradient:26`

### docs/audit_numerics_20261215/probe.py

定义 `new_model:35, base_batches:45, sft_batch:57, relative:77, time_step:82, phase:88, eval_batch:130, memory:153, bench_steps:158, sparse_parity:188, embedding:202, nonfinite_checkpoint:224, finite_input_overflow:240, main:251`

### docs/audit_numerics_20261215/summarize.py

定义 `模块级`

- `docs/audit_reasoning_corpus_adaptation.md`
- `docs/bug_audit_followup_2026-12-14.md`
- `docs/campaign.md`
- `docs/chat_protocol_implementation_plan_2026-12-14.md`
- `docs/chat_protocol_review_plan_2026-12-14.md`
- `docs/debug.log`
- `docs/eval_protocol.md`
- `docs/five_optimization_implementation.md`
- `docs/nine_item_review_technical_plan_2026-12-13.md`
- `docs/offline_run.md`
- `docs/optimization_audit_2026-12-13.md`
- `docs/optimization_implementation.md`
- `docs/optimization_implementation_2026-12-13.md`
- `docs/pipeline_audit_2026-12-14.md`
- `docs/pipeline_optimization_2026-12-15.md`
- `docs/reasoning_smoke_evidence.zip`
- `docs/reasoning_training.md`
- `docs/sft_epoch_shuffle_and_coverage_optimization.md`
- `docs/shell_validation_audit_2026-12-15.md`
- `docs/single_gpu_audit_2026-12-14.md`
- `docs/stage3_wsl_compiled_preflight.json`
- `docs/stage4_wsl_fp8_compiled_preflight.json`
- `docs/stage4_wsl_fp8_compiled_preflight_after_isolation.json`
- `docs/stage5_synthetic_cpu.json`
- `docs/stage5_synthetic_cuda.json`
- `docs/tokenizer_optimization_plan_2026-12-14.md`
- `docs/training_entry_audit_2026-12-15.md`
- `eval/zh_capability_dev_v1.jsonl`
### nanochat/__init__.py

定义 `模块级`

### nanochat/assistant_response.py

定义 `history_token_ids:60, __init__:68, feed:89, _consume:97, _record_tool_event:121, close:132, parse_generation_metadata:171`

### nanochat/attention_preflight_worker.py

定义 `probe:23, main:55`

### nanochat/calculator.py

定义 `_check_number:24, _arithmetic:32, use_calculator:43`

### nanochat/campaign.py

定义 `_now:33, _boot_id:37, _process_start_ticks:44, _digest:52, _is_sha256:60, _valid_gpu_attempt:64, _quality_policy_digest:91, _atomic_json:110, _has_exact_resume_state:134, __init__:194, locked:200, open:204, load:277, _read:281, _save:320, _checkpoint:324, _verify_sft_source:349, _quarantine_newer_checkpoints:360, _validate_report:375, _evaluation_elapsed:440, _process_alive:450, _worker_alive:458, _all_gpu_attempts:462, _start_gpu_attempt:466, set_attempt_child_pid:483, _finish_evaluation_attempt:498, _settle_interrupted_evaluations:507, _external_gpu_seconds:512, _checkpoint_budget:516, _base_used_gpu_seconds:550, _evaluation_budget:572, _campaign_budget_summary:581, _sft_used_gpu_seconds:591, start_external_evaluation:614, start_sft_training:638, start_base_training:669, finish_external_evaluation:695, spent_gpu_hours_for_sft:707, reconcile:728, next_action:776, record_evaluation:809, find_base_report:832, accept:850, choose_resumable:969`

### nanochat/chat_protocol.py

定义 `chat_protocol_record:42, chat_resume_binding:46, checkpoint_chat_protocol:51, verify_training_chat_binding:75, require_training_chat_binding:83, __init__:98, _conversation_messages:108, _validate_message_fields:118, validate_chat_fields:138, render_conversation:145, render_supervised_conversation:159, add_tokens:163, render_for_completion:266, render_next_turn:287, render_complete_assistant_prefix:309, render_complete_supervised_prefix:320`

调用 `render_next_turn → tokenizer.render_for_completion:301, render_next_turn → tokenizer.render_for_completion:306`

### nanochat/checkpoint_manager.py

定义 `log0:54, model_config_from_checkpoint:58, _patch_missing_keys:62, tokenizer_sha256:75, _optimizer_filename:79, _checkpoint_filenames:83, _file_record:87, _manifest_schema:102, _verify_manifest_files:131, _checkpoint_error:154, _save_torch:158, _save_bytes:165, _estimate_serialized_tensor_bytes:172, _estimate_checkpoint_write_bytes:199, _sync_directory:212, _check_tokenizer_directory:226, _publish_checkpoint:233, save_checkpoint:285, _check_vocab_size:390, _read_metadata:400, no_duplicate_keys:405, _read_torch:458, _verify_model_config_envelope:466, _verify_v2_model_config_envelope:478, _verify_bound_tokenizer_snapshot:494, _load_bound_tokenizer:514, _load_legacy_tokenizer:527, _load_optimizer_checkpoint:560, load_optimizer_checkpoint:584, migrate_legacy_checkpoint:601, load_checkpoint_with_tokenizer:678, load_checkpoint:749, build_model:757, find_largest_model:825, _verify_resume_metadata:845, _check_state_rank_alignment:869, aligned:873, _verify_v1_or_legacy_files:900, _verify_candidate_checkpoint:927, quarantine_rejected_checkpoint:945, export_checkpoint_model_config:1041, read_checkpoint_summary_data:1051, finalize_base_checkpoint:1062, _upgrades_base_validation_label:1162, publish_checkpoint_labels:1178, plan_checkpoint_retention:1258, reference_ids:1280, find_last_step:1393, load_model_from_dir:1425, load_model:1452, load_optimizer_state:1458`

调用 `_read_torch → torch.load:461`

### nanochat/common.py

定义 `_detect_compute_dtype:26, compute_dtype_from_name:48, compute_dtype_name:55, as_dict:73, resolve_precision_policy:84, apply_precision_policy:135, format:161, setup_default_logging:175, get_base_dir:186, download_file_with_lock:197, print0:251, print_banner:256, is_ddp_requested:270, is_ddp_initialized:277, get_dist_info:284, autodetect_device_type:296, compute_init:307, compute_cleanup:344, __init__:351, log:353, finish:355, get_peak_flops:361, get_peak_bandwidth:414`

### nanochat/context_eval.py

定义 `_record_for:25, _filler:41, _render:54, build_probe:73, candidate:85, probe_suite_sha256:132, summarize_probes:138, score_probe:192`

### nanochat/context_policy.py

定义 `_positive_length:15, __post_init__:30, check_sequence_len:45, _check_validation_record:93, check_request:118, render_completion_prompt:131, resolve_context_policy:142`

调用 `render_completion_prompt → tokenizer.render_for_completion:135`

### nanochat/cooperative_stop.py

定义 `__init__:12, install:17, _handle:22, restore:26, stop_requested_across_ranks:32, checkpoint_timer_due_on_primary:41`

### nanochat/core_eval.py

定义 `render_prompts_mc:19, render_prompts_schema:38, render_prompts_lm:58, find_common_length:88, sample_fewshot_indices:106, stack_sequences:117, batch_sequences_mc:126, batch_sequences_schema:136, batch_sequences_lm:146, forward_model:158, evaluate_example:181, evaluate_task:273`

### nanochat/dataloader.py

定义 `raise_if_distributed_loader_error:60, _training_row_groups:82, _manifest_signature:94, assert_distributed_train_loader_consistent:98, _shuffle_seed:134, __init__:143, get:148, close:158, __init__:173, append:183, finish:193, row:202, close:207, __init__:227, _check_file:237, _read:241, _evict:273, get:279, close:304, _managed_loader:309, managed:311, __init__:321, get:336, stats:361, _shuffled_document_batches:370, _document_batches:475, _dataset_signature:586, _sha256_file:595, _shard_stat:603, _manifest_shard_sha256:609, verified_parquet_sha256:617, _verify_combined_split_isolation:631, _verified_dataset_manifests:668, _restore_buffer_texts:759, tokenizing_distributed_data_loader_with_state_bos_bestfit:777, reject_sample:1038, validate_tokens:1061, encode_one:1078, refill_buffer:1099, provenance_by_ref:1236, tokenizing_distributed_data_loader_bos_bestfit:1456`

### nanochat/dataset.py

定义 `fingerprint_parquet_files:15, fingerprint_base_validation:29, add_dataset_path_argument:55, _dataset_directories:63, _parquet_files:87, _split_paths:92, list_parquet_files:115, get_parquet_paths:120, parquets_iter_batched:126`

### nanochat/disk_preflight.py

定义 `target_filesystem:10, check_free_space:20`

### nanochat/engine.py

定义 `__init__:40, reset:54, get_pos:59, validate_layout:63, check_capacity:82, get_layer_cache:90, advance:94, prefill:110, sample_next_token:141, _validated_sampling_logits:173, sampling_candidates:189, __init__:221, tool_event:232, _advance_calculator:237, __init__:304, generate_steps:310, forward_prefill:377, observe_phase:384, copy_prefill_cache:456, generate_batch:474, synchronize:536`

调用 `_advance_calculator → use_calculator:266, generate_steps → _advance_calculator:435, generate_batch → self.generate_steps:487, <module> → model.generate:542, <module> → engine.generate_steps:553`

### nanochat/eval_buckets.py

定义 `validate_length_edges:24, length_bucket:32, __init__:45, get:54, target_owners:88, add_document:118, merge:127, report:136, _merge_partials:152, _evaluate_grouped_local:185, evaluate_grouped_bpb:255`

### nanochat/execution.py

定义 `execute_code:74`

调用 `execute_code → subprocess.run:103`

### nanochat/experiment_comparison.py

定义 `_bootstrap_mean_interval:16, compare_paired_runs:25`

### nanochat/exposure_audit.py

定义 `rank_database_path:23, _nonnegative_int:30, _normalize_packed_ref:36, _physical_key:62, _packed_physical_key:71, __init__:89, _initialize_schema:127, rewind:172, record_step:178, summary:266, grouped_report:279, stage_report:294, close:319, __enter__:322, __exit__:325`

### nanochat/fixed_eval.py

定义 `_regression_thresholds:48, _repeated_ngram_ratio:65, collect_generation:72, sha256_file:106, _valid_sha256:114, _validate_messages:118, load_suite:137, case_groups:218, _iter_train_hashes_file:243, _iter_train_hashes_from_dataset:254, scan_unseen_train_hashes:278, validate_split_audit:312, check_unseen_exact_overlap:365, score_completion:378, _decimal_literal_value:393, score_case:403, normalize:416, summarize_results:429, aggregate:480, rows:496, _wilson_interval:566, compare_reports:577, fingerprint_protocol:666`

调用 `collect_generation → engine.generate_steps:77, score_case → score_completion:425`

### nanochat/flash_attention.py

定义 `add_attention_backend_argument:45, _load_flash_attention_2:53, _load_flash_attention_3:60, load:65, _check_backend:90, resolve_attention_backend:103, preflight_attention_backend:153, _run_isolated_attention_probe:211, _gather_attention_reports:284, _resolve_isolated_attention_backend:292, resolve_isolated_attention_backend:357, _safe_auto_load_failure:391, resolve_preflighted_attention_backend:417, _sdpa_attention:467, _document_attention_mask:509, packed_document_attention_masks:518, _segmented_sdpa_attention:529, _torch_fa2_attention:542, _pytorch_attention:564, check_cached_attention_backend:574, _validate_cached_attention:585, flash_attn_func:636, flash_attn_with_kvcache:675`

调用 `_run_isolated_attention_probe → subprocess.Popen:228`

### nanochat/fp8.py

定义 `_to_fp8:83, tensorwise_scale_diagnostics:112, _to_col_major:161, forward:184, backward:208, forward:253, from_float:267, compare_float8_linear:281, metrics:294, saturation_ratio:307, preflight_float8_training:337, from_recipe_name:383, convert_to_float8_training:392, _convert:406`

### nanochat/generation_config.py

定义 `validate_sampling_config:15, __post_init__:44, tools:65, as_dict:68, engine_kwargs:74, _unique_object:86, _read_generation_config:95, add_generation_arguments:115, add:117, resolve_generation_config:131`

### nanochat/gpt.py

定义 `norm:34, _window_key_count:38, _supervised_cross_entropy:43, forward:57, has_ve:61, apply_rotary_emb:65, __init__:76, forward:92, __init__:145, forward:156, __init__:164, forward:169, __init__:178, attention_backend:235, configure_attention_backend:238, prepare_inference_weights:248, parameter_bytes:262, init_weights:282, init_rotary_embeddings:347, _precompute_rotary_embeddings:352, _compute_window_sizes:369, get_device:395, estimate_flops:398, num_matmul_params:420, estimate_decode_flops:432, estimate_prefill_flops:444, kv_bytes_per_token:460, kv_read_bytes:466, num_scaling_params:477, setup_optimizer:506, _project_logits:557, _sparse_supervised_loss:563, sparse_path:578, dense_path:596, forward:603, generate:748`

### nanochat/hardware_metrics.py

定义 `nominal_peaks:10, modeled_utilization_percent:42, training_memory_components:52, storage_bytes:63, nested_tensors:80`

### nanochat/loss_eval.py

定义 `_require_finite_scored_losses:12, _synchronize_eval_error:18, _validate_eval_batch_tensors:36, evaluate_bpb:45, evaluate_sft_metrics:154`

### nanochat/mix_calibration.py

定义 `_count_map:20, _target_map:33, as_report:65, ratio:67, calibrate_mixture:93, sampling_recipe:185, validate_sampling_recipe:208, weighted_index_map:223, normalized_content_hash:271, normalize:276, summarize_content_exposures:288`

### nanochat/model_config.py

定义 `attention_window_lengths:52, ffn_width:59, validate_model_config:63, model_config_document:95, bind_model_config:104, parse_model_config:112, load_model_config_json:148, unique_keys:150`

### nanochat/offline.py

定义 `offline_enabled:18, configure_offline_environment:28, require_local_resource:39, _base_dir:47, _task_cache_issues:54, _eval_bundle_issues:78, _fa3_cache_issue:102, preflight_offline:112`

### nanochat/optim.py

定义 `adamw_step_fused:26, muon_step_fused:114, __init__:192, __init__:277, set_gradient_policy:296, _muon_effective_lr:314, _validate_step_inputs:317, _wait_for_reductions:368, _waitable:379, _check_and_clip_reduced_gradients:388, load_state_dict:446, _reduce_adamw:522, _reduce_muon:543, _compute_adamw:568, _compute_muon:609, _finish_gathers:665, step:675`

### nanochat/reasoning/__init__.py

定义 `模块级`

### nanochat/reasoning/arithmetic.py

定义 `exact_divide:11, integer_answer:17, sign_pair:21, plan_for:29, derivation:33, emit:38, verification_value:68, verification_target:85`

调用 `derivation → integer_answer:63`

### nanochat/reasoning/protocol.py

定义 `_check_mode:19, condition_prompt:24, _valid_section_order:32, structured_answer_mode:37, normalize_part_text:56, _reserved_title_line:66, parse_completion:81`

### nanochat/reasoning/verifier.py

定义 `_finish:18, _require_int:24, _digits:30, _reverse_int:39, _compute:50, _call:68, _polynomial:74, _oracle:96, format_answer:132, _normalize:138, _matches_answer:142, _json_record:149, unique:153, _start:165, _evaluate_step:170, _first_draft_error:189, _same_goal:199, _score_verified_steps:208, arithmetic_steps:259, _matches_record:263, _score_arithmetic:271, score_completion:359`

调用 `_compute → _digits if op == 'extract_integer' else _reverse_int:57, _oracle → integer_answer:101, _oracle → _digits:112, _oracle → _reverse_int:116, _oracle → _reverse_int:118, _oracle → _reverse_int:123, format_answer → _oracle:134, _score_arithmetic → format_answer:277, score_completion → _oracle:373`

### nanochat/run_identity.py

定义 `_utc_now:43, _source_files:47, source_fingerprint:71, fingerprint_manifested_parquet:87, _source_snapshot:113, _git_revision:135, local_device_topology:143, _write_json_atomic:155, __init__:168, log:223, close:235, __enter__:238, __exit__:241`

调用 `_git_revision → subprocess.run:136`

### nanochat/runtime_consistency.py

定义 `_checked_signature:19, validate_runtime_signature:47`

### nanochat/supervised_loss.py

定义 `valid_region_ids:10, resolve_region_weights:18, count_target_regions:41, sum_region_losses:46, coefficients_for_window:52, regional_metrics:59`

### nanochat/token_cache_reader.py

定义 `_file_identity:34, _require_same_file:38, _verification_inventory:47, _tokenizer_identity:83, _verify_unchanged_binding:91, __init__:134, _index_shard:206, _token_stream:234, _shard_and_group:247, _read_tokens:257, get_document:274, read_row_group:282, get_document_by_ref:294, get_provenance_by_ref:301, close:318, __enter__:324, __exit__:327`

### nanochat/tokenizer.py

定义 `_validate_text:42, _validate_encoding_runtime:87, _read_bounded:93, read_tokenizer_snapshot:107, _unique_json_object:112, _read_json_object:121, read_tokenizer_manifest:131, _check_sha256:136, _validate_version_metadata:141, _bounded_text:147, _offline_tiktoken_loading:158, reject_cache_miss:164, _validate_vocab:178, _encode_snapshot:191, __init__:214, train_from_iterator:230, from_directory:255, from_trusted_legacy_directory:292, _snapshot_bytes:310, to_snapshot_bytes:323, from_snapshot_bytes:328, get_encoding_versions:421, from_pretrained:426, get_vocab_size:437, get_special_tokens:440, id_to_token:443, encode_special:447, get_bos_token_id:452, _boundary_token_id:455, encode:470, __call__:499, decode:502, decode_single_token_bytes:505, decode_stream:508, save:520, render_conversation:536, render_supervised_conversation:546, render_complete_supervised_prefix:551, visualize_tokenization:554, render_for_completion:569, render_next_turn:577, render_complete_assistant_prefix:587, get_tokenizer:594, get_token_bytes:600`

调用 `from_trusted_legacy_directory → pickle.load:297, render_for_completion → chat_protocol.render_for_completion:575, render_next_turn → chat_protocol.render_next_turn:584`

### nanochat/training_config.py

定义 `base_batch_lr_scale:7, validate_distributed_launch:13, head_layout:32, accumulation_plan:54, validate_sft_context_length:79`

### nanochat/training_stats.py

定义 `__init__:9, start:13, stop:16, __init__:21, record_step:25, summarize:32`

### nanochat/update_diagnostics.py

定义 `capture_update_probe:8, summarize_update_probe:29`

- `outputs/01a26efe-b2fc-7bc2-8b21-f5131468dba6/nanochat优化清单_新增OPT01-OPT09_核实稳定版.xlsx`
- `pyproject.toml`
### runs/4060.sh

执行及配置行 2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 45, 47, 48, 49, 50, 51, 52, 53, 54, 56, 57, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 71, 72, 73, 74, 76, 78, 79, 80, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 156, 157, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 192, 193, 194, 195, 196, 198, 199, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 236, 237, 238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255, 256, 257, 258, 259, 260, 261, 262, 263, 264, 265, 266, 267, 268, 269, 270, 271, 272, 273, 274, 275, 276, 277, 278, 279, 280, 281, 282, 283, 284, 285, 286, 287, 288, 289, 290, 291, 292, 293, 295, 296, 297, 298, 299, 300, 301, 302, 303, 304, 305, 306, 307, 308, 309, 310, 311, 313, 314, 315, 316, 317, 318, 319, 320, 321, 322, 324, 325, 326, 327, 328, 329, 330, 331, 332, 333, 334, 335, 336, 337, 338, 339, 340, 341, 342, 343, 344, 345, 346, 347, 348, 349, 350, 351, 352, 353, 354, 355, 356, 357, 358, 359, 360, 361, 362, 363, 364, 365, 366, 367, 368, 369, 370, 371, 372, 373, 374, 375, 376, 377, 378, 379, 380, 381, 382, 383, 384, 385, 386, 387, 388, 389, 390, 391, 392, 393, 394, 395, 396, 397, 398, 399, 400, 401, 402, 403, 404, 405, 406, 407, 408, 409, 410, 411, 412, 413, 414, 415, 416, 417, 419, 420, 421, 422, 423, 424, 426, 427, 428 

- `runs/4060.yaml`
### runs/acceptance.sh

执行及配置行 2, 4, 6, 7, 8, 9, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 170, 171, 172, 173, 174, 175, 176, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193 

### runs/miniseries.sh

执行及配置行 2, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 16, 17, 18, 19, 20, 22, 23, 24, 25, 26, 27, 28, 29, 30, 32 

- `runs/reasoning_pilot.yaml`
- `runs/reasoning_smoke.yaml`
### runs/rl.sh

执行及配置行 2, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22, 23, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35 

### runs/runcpu.sh

执行及配置行 2, 14, 15, 16, 17, 18, 21, 22, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 46, 47, 48, 49, 50, 51, 52, 53 

### runs/scaling_laws.sh

执行及配置行 2, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 30 

### runs/H100_speedrun.sh

执行及配置行 2, 15, 16, 17, 18, 19, 20, 29, 35, 37, 43, 44, 45, 46, 48, 54, 55, 56 

### runs/training_helpers.sh

执行及配置行 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 38, 39, 40, 41, 42, 43, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74 

### scripts/addition2_4060.py

定义 `split:15, main:25, prompt:40, evaluate:51`

调用 `main → torch.load:34`

### scripts/addition_4060.py

定义 `generate:14, main:27, encode:45`

调用 `main → torch.load:49`

### scripts/arithmetic_run.py

定义 `problem_keys:31, check_exposure:35, signature:36, check_tokenizer:45, share_assets:84, sft_dir:90, load_state:94, updates:99, training_stats:105, assert_equal_states:113, assert_optimizer_equal:124, sft_arguments:144, train_smoke:154, _run:170, main:289`

调用 `check_tokenizer → tokenizer.render_for_completion:66, _run → run_module:186, _run → run_module:191, _run → run_module:220, _run → run_module:254, _run → run_module:276`

### scripts/base_eval.py

定义 `place_eval_bundle:60, ensure_core_bundle:87, evaluate_core:103, main:201`

调用 `main → engine.generate_batch:323, main → engine.generate_batch:331`

### scripts/base_preflight_launch.py

定义 `_require:45, _finite_nonnegative:50, _validate_extra_args:56, _expected_base_args:66, validated_recommendation:89, build_base_command:216, current_cuda_devices:232, main:248`

调用 `main → subprocess.call:278`

### scripts/base_train.py

定义 `cli_supplied:176, check_offline_resources:274, measure_phase:335, max_across_ranks:344, report_timings:352, build_model_meta:580, get_scaling_params:607, resolve_training_batch:613, resolve_training_horizon:639, fp8_module_filter:770, disable_fp8:810, make_train_loader:942, next_train_batch:957, get_lr_multiplier:1063, get_muon_momentum:1075, get_weight_decay:1088, log_run_event:1222, budget_snapshot:1234, _persist_budget_ledger_master:1252, persist_budget_ledger:1267`

调用 `<module> → engine.generate_batch:1448`

### scripts/campaign.py

定义 `__init__:18, _forward_stop:22, _start_charged_attempt:42, _run_charged:70, interrupted:88, record_cleanup_signal:131, main:157`

调用 `_run_charged → subprocess.Popen:106`

### scripts/chat_cli.py

定义 `main:21`

调用 `main → tokenizer.render_next_turn:100, main → engine.generate_steps:119`

### scripts/chat_eval.py

定义 `_sha256_json:44, _gather_item_results:49, _prepared_size:61, _render_eval_prompt:82, _preflight_task_context:86, run_generative_eval:120, run_categorical_eval:236, run_chat_eval:336`

调用 `_render_eval_prompt → tokenizer.render_for_completion:83, run_generative_eval → engine.generate_batch:154, run_generative_eval → task_object.evaluate:181, run_categorical_eval → task_object.evaluate:298`

### scripts/chat_rl.py

定义 `cli_supplied:104, get_batch:312, run_gsm8k_eval:374, get_lr_multiplier:443, cached_gsm8k_fingerprint:452, log_run_event:500, raise_if_rank_failed:522, save_rl_boundary:538`

调用 `get_batch → engine.generate_batch:337, get_batch → train_task.reward:357, run_gsm8k_eval → engine.generate_batch:397, run_gsm8k_eval → task.evaluate:409`

### scripts/chat_rl_config.py

定义 `validate_sampling_config:6, validate_runtime_config:21`

### scripts/chat_rl_rollout.py

定义 `tensorize_rollouts:6`

### scripts/chat_rl_state.py

定义 `partition_view_fingerprint:19, _matching_sft_validation_partition:30, verify_sft_validation_partition:39, parse_resume_launch_hint:51, derive_rollout_seed:62, example_index:72, update_decision:84, validate_resume_state:96, policy_probe_hash:142, full_policy_kl:150, capture_parameter_samples:168, parameter_sample_update_ratio:186, capture_policy_logits:207`

### scripts/chat_sft.py

定义 `cli_supplied:184, validate_data_policy:188, mark_startup_phase:308, val_task_for_index:694, val_task_for_index:699, training_data_fingerprint:730, effective_optimizer_groups:867, build_packer:902, render:906, source_info:924, packed_to_tensors:959, packed_answer_mask:980, empty_batch:1160, evaluation_batches:1168, build_val_loader:1176, build_test_loader:1178, get_lr_multiplier:1187, get_muon_momentum:1192, record_run_event:1338, report_sft_timings:1342, supervised_source_labels:1369, content_hash_for_index:1375, task_for_train_index:1381, stop_reason:1393, validation_label:1405, save_sft_boundary:1419, exposure_summary:1469, final_eval_report_path:1617, read_final_eval_report:1621, publish_final_eval_report:1639, run_final_test:1667, centered_mean:1855`

调用 `packed_answer_mask → extract_answer:1005`

### scripts/chat_sft_core.py

定义 `capture_training_rng:25, _rng_byte_tensor:43, _decode_training_rng:50, validate_training_rng_snapshot:92, restore_training_rng:101, record_sft_event:111, resolve_sft_value:131, inherited_base_lr_scale:142, validation_capacity:155, validate_sft_final_eval_report:163, lr_multiplier:176, scheduled_learning_rates:206, effective_token_scale:222, split_task_holdout:229, initial_early_stop_state:246, advance_early_stopping:256, suffix_answer_token_mask:299, supervision_labels:321, validate_resume_metadata:331, __init__:383, __iter__:430, _record_rejection:433, _make_local_order:442, _fill:447, prepare_example:489, _fail_unsupported_chat_field:525, __next__:530, state_dict:595, load_state_dict:634`

### scripts/chat_sft_offline.py

定义 `sft_offline_issues:15, require_sft_offline_resources:123`

### scripts/checkpoint_retention.py

定义 `main:9`

### scripts/context_eval.py

定义 `_target_lengths:31, _render_prompt:43, main:51`

调用 `_render_prompt → tokenizer.render_for_completion:48, main → engine.generate_batch:188`

### scripts/experiment_compare.py

定义 `main:10`

### scripts/export_model_config.py

定义 `main:10`

### scripts/fixed_eval.py

定义 `_gather_failure:50, main:61`

调用 `main → collect_generation:233`

### scripts/fp8_numerics.py

定义 `load_model_config:45, eligible_shapes:49, _generator:69, make_case:73, run_variant:99, error_stats:134, fp8_diagnostics:178, load_thresholds:189, judge_case:214, _write_report:245, measure:253, main:375`

### scripts/infer_bench.py

定义 `weight_bytes:57, package_version:62, estimate_temporary_weight_bytes:69, percentile:85, _count_step:96, bench_generate:112, observe_phase:124, bench_prefill_forward:176, observe:181, build_prompt:201, main:220`

调用 `bench_generate → engine.generate_steps:132, bench_prefill_forward → engine.generate_steps:190`

### scripts/inspect_checkpoint.py

定义 `summarize_checkpoint:20, main:90`

### scripts/migrate_checkpoint_tokenizer.py

定义 `main:9`

### scripts/migrate_tokenizer_snapshot.py

定义 `_file_record:19, migrate_tokenizer_snapshot:29, main:90`

### scripts/mix_calibration.py

定义 `_read_json_mapping:23, counts_from_checkpoint:30, counts_from_audit:46, main:102`

### scripts/optimization_experiments.py

定义 `parse_candidate:35, resolve_ffn_hidden_dim:49, build_candidate:56, optimizer_storage_report:150, preflight_command:190, _terminate_process_group:200, run_isolated_preflight:209, assess_memory_margin:267, preflight_with_auto_fallback:285, gpu_preflight:329, recommended_preflight_trial:371, base_cli_preflight_args:384, main:428`

### scripts/optimization_hotspot_bench.py

定义 `get_bos_token_id:28, get_vocab_size:31, encode:34, synthetic_lengths:38, _sync:45, benchmark_loader:50, benchmark_packing_operations:110, build_document_mask:172, _time_torch:183, benchmark_attention:214, forward_backward:233, run_benchmarks:255, main:287`

### scripts/optimization_preflight_worker.py

定义 `_write_report:24, classify_error:31, _convert_fp8:45, eligible:50, _memory:59, _bind_attention_in_disposable_worker:71, _all_ranks_finite:85, _watch_parameters:93, _one_update:107, probe:156, main:280`

### scripts/optimization_profile.py

定义 `__init__:33, used_gpu_seconds:60, remaining_gpu_seconds:64, remaining_wall_seconds:68, can_start_step:71, snapshot:82, __init__:100, _write_trace:113, start:120, step:138, close:144, __init__:169, _synchronize:184, start:188, finish:201, summarize_phase_profiles:215, distribution:239, percentile:241, write_phase_summary:295, summarize_training_events:306`

### scripts/precision_compare.py

定义 `compare_logits:47, summarize_pairs:83, _fp8_tensorwise_compute:100, eligible:104, _evaluate_prefixes:120, _paired_generation:131, _paired_generation_delta:231, _write_report:265, run:281, main:446`

调用 `_paired_generation → collect_generation:145, _paired_generation → collect_generation:157, run → tokenizer.render_for_completion:311`

### scripts/reasoning_eval.py

定义 `_ordered_groups:27, _failed_prediction:50, _score_response:59, evaluate_cases:95, _metrics:161, summarize:189, _arithmetic_metrics:213, fraction:221, main:261`

调用 `_score_response → score_completion:60, evaluate_cases → tokenizer.render_next_turn:124, evaluate_cases → tokenizer.render_for_completion:128, evaluate_cases → engine.generate_steps:144`

### scripts/reasoning_run.py

定义 `validate:54, read_config:79, run_module:88, check_pretrain_overlap:100, require_finite:113, verify_completed:127, exposure_sha256:145, evaluate:158, paired_complete_success:184, adapt:185, train:195, score_test:275, main:314`

调用 `run_module → subprocess.run:97, evaluate → run_module:160, train → run_module:217, train → run_module:224, train → run_module:245`

### scripts/sft_admission.py

定义 `_json:27, _sha256_file:31, _file_identity:39, _reject_sidecars:44, __init__:54, _validate_record:120, get:140, close:153, prepare_examples:159, combine_admission_plans:228`

### scripts/tok_benchmark.py

定义 `_percentile:38, _grid:43, _peak_rss_kib:53, benchmark:60, main:123`

### scripts/tok_eval.py

定义 `print_comparison:209`

### scripts/tok_train.py

定义 `canonical_sha256:40, quota_budgets:45, _file_stamp:70, file_record:74, _fallback_source:85, _may_use_fallback_source:89, sampling_inputs:115, _check_shard_stamps:158, sample_stats:164, text_iterator:175, _record_window:223, _sampled_report:244, _require_nonempty_sample:261, _matching_manifest:269, main:297, _train_or_reuse:333`

### scripts/training_result.py

定义 `_completed_checkpoint:26, _sweep_row:57, _write_results:88, main:112`

### tasks/arc.py

定义 `__init__:10, eval_type:17, num_examples:20, get_example:23, evaluate:42`

### tasks/common.py

定义 `__init__:36, __len__:40, shuffle:43, __getitem__:48, load_hub_dataset:54, __init__:150, eval_type:163, num_examples:167, get_example:170, __len__:173, __getitem__:178, evaluate:185, __init__:195, num_examples:211, get_example:214, __init__:230, num_examples:236, get_example:239, render_mc:247`

### tasks/gsm8k.py

定义 `extract_answer:23, __init__:40, eval_type:47, num_examples:50, get_example:53, evaluate:88, reward:114`

调用 `evaluate → extract_answer:105, evaluate → extract_answer:106, reward → self.evaluate:119`

### tasks/humaneval.py

定义 `extract_imports:12, extract_program:24, __init__:49, eval_type:55, num_examples:58, get_example:61, evaluate:80`

调用 `evaluate → execute_code:105`

### tasks/lccc.py

定义 `__init__:19, num_examples:46, get_example:49, get_example_decision:54, audit_examples:90, classify_lccc_turns:111, render_lccc_conversation:135`

### tasks/mmlu.py

定义 `__init__:13, eval_type:22, num_examples:25, get_example:28, evaluate:49`

### tasks/smoltalk.py

定义 `__init__:16, num_examples:22, preflight_chat_fields:25, get_example:50`

### tests/test_acceptance_script.py

定义 `_run:15, test_cpu_gate_propagates_pytest_result_and_saves_report:39, test_quality_gate_requires_explicit_sealed_inputs:47, test_cpu_gate_uses_the_explicit_interpreter:55, test_cpu_gate_defaults_include_data_auditor_with_import_path:65, test_quality_gate_rejects_the_development_suite:81`

调用 `_run → subprocess.run:22`

### tests/test_arithmetic_corpus.py

定义 `tables:12, test_publish_matches_native_loader_and_preserves_source:24, test_identity_keeps_order_but_group_collapses_commutative_operations:52, test_rejects_bad_json_or_schema:60, test_rejects_wrong_answer_without_publication:66`

### tests/test_arithmetic_eval.py

定义 `test_no_gold_and_scoring_after_generation:10, render:17, generate:22, response:40, test_strict_shell_distinguishes_answer_content_from_termination:48, test_required_steps_remain_in_denominator_on_empty_generation:57`

### tests/test_arithmetic_experiments.py

定义 `test_equal_update_count_does_not_substitute_for_matched_exposure:11, test_smoke_rejects_extended_budget_before_creating_directory:18, test_resume_comparison_checks_tensor_slots_and_optimizer_metadata:26`

### tests/test_arithmetic_verifier.py

定义 `test_valid_arithmetic_cases:18, test_division_rejects_invalid_or_fractional_divisor:30, test_each_failure_is_separate:47, test_rejects_shortcut_and_appendage:57`

调用 `test_valid_arithmetic_cases → score_completion:20, test_each_failure_is_separate → score_completion:49, test_rejects_shortcut_and_appendage → score_completion:60, test_rejects_shortcut_and_appendage → score_completion:62`

### tests/test_assistant_response.py

定义 `encode_special:13, decode_single_token_bytes:16, decode:21, _step:25, test_streaming_batches_keep_unicode_raw_history_and_provenance:30, test_parser_rejects_success_claims_for_model_sampled_or_partial_output:59`

### tests/test_attention_fallback.py

定义 `require_cuda_backend:22, test_auto_kernel_probe_failure_does_not_retry_in_same_cuda_process:35, resolve:38, probe:42, test_auto_safe_kernel_import_failure_can_try_next_backend:56, resolve:59, test_auto_wrapped_cuda_load_failure_does_not_retry:75, resolve:78, test_preflight_cached_chunk_stays_within_model_context:96, fake_forward:99, fake_cached:102, test_sdpa_public_attention_respects_noncausal_and_both_window_sides:131, compare_flash_with_sdpa:160, compare:164, assert_close:174, test_gpu_cached_read_only_sliding_window:184, test_gpu_cached_overflow_preserves_state:203, test_basic_causal:228, run:235, test_full_context:242, run:249, test_sliding_window:256, run:264, test_gqa:271, run:281, test_larger_model:288, run:295, test_kvcache_prefill:302, run:311, test_kvcache_single_token:325, run:336, test_kvcache_single_token_sliding_window:352, run:369, test_backward_gradients_match:390, run:400, test_gqa_kvcache_chunk:424, run:437, test_basic_forward:462, test_backward:475, test_kvcache:492, test_cached_attention_rejects_full_cache_before_backend_dispatch:536, forbidden_kernel:544, test_cached_attention_can_fill_last_slot_exactly:559, test_validated_cache_position_matches_strict_path_without_scalar_reads:575, record_item:592, test_validated_cache_position_still_checks_capacity_and_backend:612, test_cached_attention_prevalidates_inputs_without_mutation:635, test_cached_attention_read_only_uses_valid_prefix_and_left_window:678, test_torch_fa2_late_window_rejection_does_not_write_cache:698, test_torch_fa2_training:714, run:720, test_torch_fa2_cached_decode:733, mock_flash_loaders:756, unused_kernel:757, load:766, test_auto_selection_order:786, test_cli_overrides_environment:798, test_environment_backend:812, test_explicit_unavailable_backend_raises:820, test_unsupported_dtype_rejects_explicit_fa2:828, test_sdpa_and_cpu_paths_skip_flash_loaders:835, test_invalid_environment_backend_raises:844`

### tests/test_base_preflight_launch.py

定义 `_devices:14, report:21, fake_probe:22, test_launch_pins_backend_batch_and_torchrun:85, test_stale_or_mixed_recommendation_is_rejected:114, test_extra_args_cannot_override_probed_configuration:129, test_current_gpu_or_precision_mismatch_rejected:135, test_monitor_only_gradient_policy_is_launchable:145, test_gradient_clip_stats_must_match_trial:164, test_cli_can_validate_and_print_without_launch:173`

### tests/test_base_signal_resume.py

定义 `_make_tokenizer:48, _write_shard:58, _run_training:65, _events:84, _assert_same_state:90, _replay_prefetched_batch:108, _assert_trajectory_state:134, stable_loader_states:135, test_base_sigterm_saves_one_boundary_then_resumes_same_two_step_plan:148, test_terminal_signal_resume_finishes_evaluation_offline_without_rewriting_weights:271`

调用 `_run_training → subprocess.run:76`

### tests/test_calculator.py

定义 `test_arithmetic_and_thousands_separators:12, test_string_commas_are_literal:24, test_rejects_unsupported_or_over_budget_expressions:30, test_runs_in_worker_threads:39, test_preserves_existing_signal_handler_and_timer:45`

调用 `test_arithmetic_and_thousands_separators → use_calculator:20, test_arithmetic_and_thousands_separators → use_calculator:22, test_string_commas_are_literal → use_calculator:25, test_string_commas_are_literal → use_calculator:26, test_string_commas_are_literal → use_calculator:27, test_string_commas_are_literal → use_calculator:28, test_rejects_unsupported_or_over_budget_expressions → use_calculator:37, test_preserves_existing_signal_handler_and_timer → use_calculator:54, test_preserves_existing_signal_handler_and_timer → use_calculator:55, test_preserves_existing_signal_handler_and_timer → use_calculator:56`

### tests/test_campaign.py

定义 `make_campaign:19, write_checkpoint:28, fake_latest:40, test_sft_resume_scaler_required_only_for_fp16:52, test_fresh_run_ids_are_unique_and_resume_is_frozen:73, test_resume_routes_every_stage_and_acceptance_binds_reports:108, fake_checkpoint:113, eval:137, __call__:139, fake_build_model:141, test_ambiguous_resume_requires_an_explicit_run:253, test_legacy_sft_route_rejects_resume_but_can_evaluate_completed_checkpoint:260`

### tests/test_campaign_budget.py

定义 `_campaign:22, fake_latest:23, _record_base_report:51, test_failed_and_interrupted_attempts_are_charged_once_before_sft:65, test_cap_prevents_another_evaluation_and_sft_preflight:91, test_sft_evaluation_does_not_double_charge_base_and_catches_late_base_charge:108, test_sft_failure_before_first_checkpoint_is_carried_into_retry_and_resume:145, test_base_failure_before_first_checkpoint_is_charged_on_retry:187, test_command_wrapper_charges_a_failing_process:225, test_command_wrapper_forwards_stop_before_killing_child:237, poll:245, wait:248, test_command_wrapper_translates_hangup_and_settles_ledger:269, poll:278, wait:281, test_command_wrapper_forwards_stop_during_startup:300, poll:308, wait:311, interrupt:318, spawn:321, test_second_signal_does_not_interrupt_child_cleanup:340, poll:348, wait:351, killpg:359, test_sft_wrapper_injects_cumulative_spend:376, test_evaluation_wrapper_times_out_at_budget_deadline:400, test_acceptance_rechecks_budget_and_rejects_live_attempts:412, test_orphaned_child_blocks_recovery_until_it_exits:453`

调用 `wait → subprocess.TimeoutExpired:353, test_orphaned_child_blocks_recovery_until_it_exits → subprocess.Popen:455`

### tests/test_campaign_process.py

定义 `_run:55, test_campaign_fresh_resume_and_evaluation_retry:72`

调用 `_run → subprocess.run:65`

### tests/test_chat_cli.py

定义 `test_one_shot_treats_commands_as_text_and_uses_full_context:13, render_next_turn:18, __init__:27, generate_steps:30, test_empty_explicit_prompt_is_a_usage_error:49, test_cli_displays_complete_calculator_result_without_reencoding_history:57, render_next_turn:63, decode_single_token_bytes:67, check_request:79, __init__:85, generate_steps:88`

### tests/test_chat_eval_report.py

定义 `render_for_completion:11, decode:15, get_bos_token_id:18, encode:21, check_request:26, check_sequence_len:29, __init__:34, get_device:37, __call__:40, __init__:47, __len__:52, __getitem__:55, evaluate:58, __init__:63, __len__:67, __getitem__:70, __init__:76, render_for_completion:79, test_generative_item_report_keeps_real_stop_and_tool_mode:84, generate_batch:90, test_generative_tool_report_preserves_legacy_scorer_completion:112, encode_special:121, generate_batch:127, test_categorical_item_report_and_nonfinite_gate:145, test_generative_preflight_reuses_bounded_local_examples:161, generate_batch:169, test_categorical_preflight_reuses_batched_examples:178, test_full_prompt_is_rejected_before_scoring:190, render_for_completion:194, __getitem__:199, check_request:203, check_sequence_len:207, __call__:212, generate_batch:218`

调用 `render_for_completion → super().render_for_completion:81`

### tests/test_chat_protocol.py

定义 `tokenizer:15, test_v1_wrappers_preserve_segments_targets_and_history:19, test_unsupported_fields_are_rejected_before_packing:46, test_protocol_binding_refuses_legacy_exact_resume_and_partial_records:63, test_smoltalk_raw_preflight_uses_cached_parquet:86, test_packing_restore_rejects_invalid_buffer_values:109`

调用 `test_v1_wrappers_preserve_segments_targets_and_history → tokenizer.render_for_completion:40, test_v1_wrappers_preserve_segments_targets_and_history → tokenizer.render_next_turn:43, test_unsupported_fields_are_rejected_before_packing → tokenizer.render_for_completion:50`

### tests/test_chat_rl_checkpoint.py

定义 `_save_and_restore_rl_rank:22, test_two_rank_rl_checkpoint_publishes_and_restores_optimizer_and_cursor:69`

### tests/test_chat_rl_config.py

定义 `test_valid_sampling_groups_use_all_requested_samples:11, test_invalid_sampling_groups_fail_before_training:23, test_runtime_config_rejects_invalid_schedule_before_loading:28`

### tests/test_chat_rl_entry_smoke.py

定义 `__init__:21, num_examples:25, get_example:28, reward:34, evaluate:37, __init__:44, generate_batch:48, _run_rl:68, test_rl_zero_target_skip_and_resume_match_continuous_run:86, track_policy_forward:94, fake_source_model:101, fingerprint:144, reject_generation:223, with_overlong_prompt:228`

调用 `_run_rl → runpy.run_module:83`

### tests/test_chat_rl_rollout.py

定义 `_sample:6, test_rl_targets_include_sampled_eos_and_exclude_prompt_tool_and_padding:17, test_rl_rejects_mismatched_terminal_metadata:29`

### tests/test_chat_rl_state.py

定义 `test_rollout_seed_and_cursor_are_stable_and_cover_all_samples:20, test_collective_update_decision_has_zero_target_priority:29, test_resume_state_rejects_counter_cursor_and_rank_mismatch:37, test_legacy_rl_resume_is_rejected_after_dev_partition_change:87, test_rl_partition_fingerprint_and_sft_source_gate:101, test_malformed_rl_resume_launch_hint_has_clear_error:124, test_full_policy_kl_is_directional_and_uses_complete_vocab:135, test_parameter_probe_reports_bounded_sample_and_rng_roundtrip:145, __init__:147`

### tests/test_chat_sft_core.py

定义 `test_sft_legacy_base_batch_scale_and_validation_capacity:23, conversation:32, make_packer:37, test_builtin_holdout_views_share_source_and_never_overlap:46, __init__:48, num_examples:52, get_example:55, test_one_logical_epoch_covers_each_index_once_across_uneven_ranks:72, test_empty_rank_and_rejected_examples_terminate_and_are_accounted_for:93, test_packing_audit_tracks_targets_padding_crop_and_rejection_source:110, render:111, test_per_item_supervised_tokens_match_final_packed_targets_and_source_labels:134, test_packing_aligns_shifted_targets_document_ids_and_padding:147, test_packer_state_roundtrip_preserves_buffer_order:162, test_repeating_all_invalid_source_yields_bounded_empty_batch:173, test_one_invalid_rank_can_contribute_zero_while_another_has_targets:181, test_repeating_epochs_shuffle_reproducibly_without_rank_overlap:189, test_repeating_state_roundtrip_preserves_epoch_permutation:212, test_epoch_first_changes_update_windows_and_resumes_with_buffer:226, update_windows:229, test_interrupted_resume_replays_identical_rank_windows:268, make_streams:270, take_windows:272, test_resume_requires_matching_data_config_scaler_and_optimizer_policy:291, test_sft_rng_json_roundtrip_replays_random_training_updates:318, update:327, test_sft_cuda_rng_json_roundtrip_restores_local_device:359, test_sft_v3_resume_validates_every_rank_rng_and_preserves_v2_compatibility:373, test_resume_inherits_effective_context_and_batch_values:436, test_committed_schedule_clamps_and_effective_token_scaling:446, test_warmup_caps_numerator_before_division:459, test_warmup_stays_monotonic_at_peak_and_keeps_safe_legacy_values:464, test_unsafe_legacy_warmup_is_refused:477, test_invalid_scaled_learning_rate_cannot_partially_modify_groups:482, _gloo_short_window_worker:490, test_cpu_gloo_empty_rank_and_short_final_accumulation:522, _gloo_record_event_worker:536, __init__:540, log:543, test_distributed_sft_record_error_reaches_every_rank:566`

### tests/test_chat_sft_offline.py

定义 `options:13, test_sft_offline_preflight_is_inert_online:24, test_sft_offline_preflight_aggregates_model_and_data_missing:29, test_sft_offline_preflight_checks_bound_tokenizer_and_active_eval_tasks:37, test_builtin_sft_dev_preflight_does_not_require_public_test_data:65, test_sft_offline_requires_warm_start_shards_only_at_matching_world_size:73, _gloo_sft_offline_worker:91, test_sft_offline_failure_is_identical_on_all_ranks:112`

### tests/test_checkpoint_faults.py

定义 `_tokenizer:21, _metadata:31, _save:44, test_enospc_after_preflight_preserves_previous_step_and_allows_retry:52, fail_mid_write:61, fail_mid_write:72, test_concurrent_saves_publish_only_one_verified_step:97, save:100, test_missing_rank_shard_falls_back_only_for_automatic_resume:115, test_quarantine_preserves_rejected_boundary_and_allows_republication:131, interrupt_archive:149, test_retention_ignores_invalid_metadata_in_campaign_quarantine:177, _failing_rank_worker:194, fail_one_shard:203, test_one_rank_write_failure_is_reported_to_all_ranks_without_publication:221`

### tests/test_checkpoint_manager.py

定义 `write_legacy_checkpoint:20, make_tokenizer:25, small_config:42, save:47, test_checkpoint_summary_reads_bound_groups_without_modifying_checkpoint:54, test_checkpoint_labels_share_verified_steps_without_removing_history:76, test_base_best_label_can_recover_after_validation_protocol_migration:102, _interrupted_terminal_checkpoint:131, test_terminal_completion_rejects_mismatched_or_unsafe_updates:155, test_terminal_completion_is_atomic_and_preserves_step_identity:171, fail_publication:178, test_build_model_assigns_legacy_checkpoint_without_initializing_weights:204, unexpected_initialization:224, test_checkpoints_share_snapshot_and_transfer_between_stages:250, unexpected_global_tokenizer:265, test_weights_reject_compatible_size_with_different_tokenizer:284, test_rejects_bad_snapshot_before_reading_weights:300, unexpected_weights:309, test_model_and_optimizer_reject_files_from_another_step:317, test_incomplete_save_keeps_previous_step_discoverable_and_can_retry:331, interrupted_replace:336, test_legacy_pickle_fingerprint_needs_migration_before_weights:353, test_historical_pattern_requires_matching_weight_binding:364, read_mismatched_weights:371, test_migration_validates_legacy_fingerprint_and_carries_optimizer_shards:381, test_migration_requires_trusted_original_for_model_only_legacy_step:422, test_v2_rejects_content_and_manifest_damage_before_deserialization:456, test_v2_manifest_rejects_unsafe_inventory:489, test_v2_selector_distinguishes_model_use_and_exact_resume:514, test_v1_remains_readable_but_is_marked_without_content_hash:535, test_v2_manifest_failure_cannot_be_downgraded_to_v1:553, test_automatic_model_load_records_fallback_source:563, test_automatic_selection_does_not_hide_configuration_incompatibility:579, test_tokenizer_symlinks_are_rejected_on_save_and_load:595, test_checkpoint_disk_preflight_rejects_before_writing_step_files:615, reject:616, test_retention_plan_keeps_labels_downstream_sources_and_recent_steps:629, test_campaign_sft_retention_keeps_base_provenance:661, save_step:679, test_misassigned_rank_data_state_is_not_selected_for_resume:714`

调用 `test_v1_remains_readable_but_is_marked_without_content_hash → torch.load:544`

### tests/test_context_eval.py

定义 `_encode:9, test_probe_uses_actual_tokens_without_truncation_and_places_needle:13, test_probe_generator_is_reproducible_and_rejects_unavailable_length:31, test_scoring_and_effective_length_are_limited_to_tested_positions:50, test_context_cli_report_records_actual_lengths_and_run_identity:72, get_bos_token_id:76, __call__:79, decode:82, check_request:89, __init__:94, generate_batch:97, __init__:104, log:107, close:110`

### tests/test_context_policy.py

定义 `__init__:14, size:17, model:22, test_unvalidated_new_and_old_checkpoints_use_training_length:32, test_zero_generation_budget_checks_prompt_without_model_forward:41, test_product_limit_still_counts_last_emitted_token:48, test_generation_physical_capacity_excludes_last_emitted_token:58, test_final_left_window_counts_current_position:68, test_generation_rejects_when_processed_length_exceeds_capacity:85, test_unvalidated_metadata_cannot_raise_default_limit:93, test_training_length_must_match_saved_model_config:101, test_validation_candidate_needs_explicit_mode_and_technical_capacity:106, test_validation_candidate_rejects_incompatible_model:125, test_validated_default_requires_bound_record_and_matching_model:133, test_validated_record_cannot_be_copied_to_other_weights:154, test_validated_length_alone_does_not_raise_default_limit:170, test_core_scoring_rejects_oversized_sequence_before_truncation_or_forward:179, __call__:184, get_bos_token_id:188, __call__:191, test_chat_eval_preflight_reports_all_oversized_samples_without_scoring:203, render_for_completion:205`

### tests/test_cooperative_stop.py

定义 `test_handler_only_records_request_and_restores_handlers:14, test_remote_rank_request_stops_every_rank:28, remote_requested:29, _timer_rank:37, test_checkpoint_timer_follows_rank_zero_when_clocks_disagree:50`

### tests/test_core_eval_validity.py

定义 `test_fewshot_indices_match_previous_seeded_sampling:19, test_fewshot_indices_keep_oversubscribed_failure:28, get_bos_token_id:34, test_core_rejects_empty_task:38, test_core_checks_only_the_scoring_span:44, test_core_rejects_empty_candidate_span:61, test_core_remote_rank_failure_is_reported_before_score_reduction:70, gather:73, test_core_bundle_rejects_empty_task_list:86, test_core_subsample_excludes_test_demonstrations:95, render:115, get_bos_token_id:122, __call__:125, __call__:129, test_core_score_limit_keeps_the_same_fewshot_prompts:140, evaluate:144, test_core_distributed_score_limit_covers_only_selected_queries:159, evaluate:162, gather:166, reduce:170, test_core_distributed_score_limit_mismatch_is_rejected_before_reduction:186, gather:189`

### tests/test_dataloader_resume.py

定义 `get_bos_token_id:16, encode:19, training_shards:24, read_batches:33, test_lossless_validation_replays_tail_and_counts_every_document_once:38, encode:40, loader:48, test_parquet_byte_verification_reuses_unchanged_identity:67, trace:76, make_loader:102, read_document_epochs:110, expected_physical_ref:127, test_shuffled_raw_reads_cover_each_epoch_once_across_ranks:136, test_resume_replays_current_batch_and_following_batches:181, test_resume_rejects_older_dataloader_states:199, test_resume_replays_zero_target_batch_before_next_shuffled_epoch:208, encode:210, loader:218, test_resume_replays_buffer_with_cross_epoch_duplicate_refs:243, tiny_loader:249, test_resume_rejects_changed_shuffle_seed:289, test_train_shuffle_does_not_advance_global_rng:297, test_validation_documents_keep_original_order_for_all_seeds:311, first_epoch:318, test_train_requires_a_nonempty_group_per_rank:331, test_resume_rejects_changed_rank_or_world_size:345, test_resume_rejects_changed_dataset:354`

### tests/test_dataset.py

定义 `test_validation_fingerprint_detects_same_size_byte_change:15, test_reads_local_parquet_splits:26, test_explicit_dataset_dir_overrides_environment:50, test_dataset_dir_must_be_configured:66, test_dataset_dir_must_exist_and_be_a_directory:73, test_dataset_requires_train_and_validation_shards:84, _write_split_shard:92, test_base_validation_fingerprint_checks_order_and_reads_legacy_checkpoints:100, test_repeated_dataset_arguments_read_only_the_requested_split:125, test_structured_dataset_recurses_within_each_split:146, test_structured_dataset_does_not_fall_back_to_flat_files_for_a_missing_split:158, test_mixed_dataset_layouts_support_training_but_require_test_for_each_root:169, test_duplicate_dataset_roots_are_rejected:188, test_distributed_batches_rotate_across_shards_and_resume:194, test_distributed_batches_fail_if_a_rank_has_no_rows:212`

### tests/test_distributed_dataloader_config.py

定义 `get_bos_token_id:20, encode:23, _gloo_config_worker:27, _run_gloo_case:82, test_distributed_train_loader_config:139`

### tests/test_document_boundaries.py

定义 `get_bos_token_id:26, encode:29, tiny_shard:34, packed_loader:44, test_optional_loader_phase_timing_preserves_batch_and_resume_state:56, test_packing_masks_only_cross_document_targets_and_replays:83, test_cuda_packed_batches_match_cpu_with_reused_buffers:131, record_empty:135, test_legacy_batches_and_unstated_mode_in_v2_resume:161, test_manifest_bytes_and_cleaning_policy_bind_loader_resume:181, test_strict_loader_detects_duplicates_between_dataset_directories:225, test_legacy_full_shard_hash_detects_same_size_same_mtime_change:239, test_row_group_cache_is_bounded_optional_and_preserves_batches:269, test_row_group_cache_first_pass_has_no_hit_and_rejects_changed_file:292, encode:305, test_bad_rows_are_located_skipped_and_resume_stats_replay:311, loader:319, test_whitespace_only_legacy_rows_cannot_become_bos_targets:342, test_all_rejected_rows_end_after_one_read_epoch:353, test_bos_only_documents_yield_zero_targets_for_global_window_decision:365, get_bos_token_id:367, encode:370, test_distributed_all_rejected_rank_yields_zero_gradient_batch:386, test_distributed_empty_val_rank_yields_global_sync_batch:406, test_bad_row_group_can_be_isolated_when_policy_skips:420, fail_one_group:429, test_offline_tokens_reuse_online_shuffle_packing_resume_and_provenance:451, to_snapshot_bytes:453, get_bos_token_id:456, get_vocab_size:459, get_encoding_versions:462, encode:465, loader:488, test_segmented_sdpa_matches_separate_attention_for_full_and_sliding:525, test_segmented_gpu_gqa_keeps_fused_backend_selection_from_leaking:562, test_gpt_reuses_one_document_attention_mask_for_each_window:580, count_masks:591, test_gpt_b_logits_loss_and_gradients_ignore_changed_a:603, run:626`

### tests/test_embedding_precision_optimizer.py

定义 `make_optimizer:11, test_fp32_moments_survive_bf16_parameter_checkpoint_restore:18, test_state_policy_mismatch_rejected_before_loading:44, test_moment_shape_mismatch_rejected_before_loading:61, test_fp32_moment_resume_matches_uninterrupted_cuda_step:79`

### tests/test_engine.py

定义 `__init__:34, get_device:39, forward:42, __init__:56, forward:62, __init__:77, encode_special:89, get_bos_token_id:92, encode:95, decode:101, test_pure_llm_provenance:108, forward:113, test_kv_cache_basic:132, test_kv_cache_prefill:172, test_kv_cache_advance_rejects_invalid_input_without_mutation:207, test_kv_cache_advance_rejects_invalid_current_position:219, test_kv_cache_prefill_validates_all_source_state_before_copy:230, test_kv_cache_prefill_rejects_short_value_cache_before_copy:254, test_kv_cache_prefill_expands_smear_state:273, test_multi_sample_first_token_diversity:286, test_seed_reproducibility:329, test_temperature_zero_determinism:342, test_max_tokens_respected:354, test_zero_tokens_skips_cache_allocation_and_forward:366, fail_if_allocated:371, test_explicit_generation_budget_rejected_before_cache_or_forward:381, fail_if_allocated:385, test_zero_budget_oversized_prompt_is_rejected_before_forward:394, test_stream_exhaustion_does_not_decode_after_last_token:410, test_default_generation_budget_stops_unterminated_stream:420, test_default_generation_budget_rejects_full_prompt_without_forward:431, test_tool_output_is_complete_and_counts_toward_generation_budget:446, forward:448, test_tool_failure_does_not_inject_output_or_stop_generation:474, forward:478, test_engine_tool_events_preserve_each_candidates_raw_sample_metadata:493, run:497, draw:500, test_num_samples_count:537, test_different_seeds_introduce_variation_when_temperature_nonzero:548, test_all_candidates_end_on_first_token_without_decode_cache:569, __init__:573, test_generate_batch_fixed_mode_does_not_treat_terminal_ids_as_stop:593, test_early_ended_candidate_freezes_while_other_continues:605, __init__:609, scripted_sample:615, test_all_candidates_reach_length_without_extra_forward:636, test_forced_terminal_in_one_candidate_does_not_end_other:650, __init__:654, scripted_sample:662, test_single_sample_reuses_one_cache_and_prefill_observer_runs_once:683, __init__:687, observe:694, test_top_k_cutoff_ties_use_lowest_token_ids:707, test_greedy_sampling_skips_top_k_without_changing_ties_or_rng:719, test_stochastic_top_k_keeps_seeded_ties_and_masked_candidates:739, test_invalid_sampling_config_rejected_before_model_forward:762, test_nonfinite_or_all_masked_sampling_logits_fail:779, test_tiny_temperature_has_finite_normalized_probabilities:787, test_extreme_temperature_keeps_ties_and_masked_probabilities_valid:800, sample:808, test_high_temperature_preserves_mass_across_an_overflowing_fp32_gap:828, sample:835, test_ordinary_temperature_preserves_fp32_probabilities_and_seeded_sample:845, sample:854, test_generate_batch_metadata_keeps_terminal_and_forced_tokens:865, __init__:867, test_phase_observer_sees_prefill_first_sample_and_cache_copy:884, observe:887`

调用 `test_pure_llm_provenance → Engine(Probe(), ByteTokenizer()).generate_steps:123, test_multi_sample_first_token_diversity → engine.generate_steps:309, test_seed_reproducibility → engine.generate_batch:336, test_seed_reproducibility → engine.generate_batch:337, test_seed_reproducibility → engine.generate_batch:338, test_temperature_zero_determinism → engine.generate_batch:348, test_temperature_zero_determinism → engine.generate_batch:349, test_temperature_zero_determinism → engine.generate_batch:350, test_max_tokens_respected → engine.generate_batch:361, test_zero_tokens_skips_cache_allocation_and_forward → engine.generate_steps:375, test_zero_tokens_skips_cache_allocation_and_forward → engine.generate_batch:377, test_explicit_generation_budget_rejected_before_cache_or_forward → engine.generate_steps:390, test_zero_budget_oversized_prompt_is_rejected_before_forward → engine.generate_steps:398, test_stream_exhaustion_does_not_decode_after_last_token → engine.generate_steps:414, test_default_generation_budget_stops_unterminated_stream → engine.generate_steps:425, test_default_generation_budget_rejects_full_prompt_without_forward → engine.generate_steps:436, test_tool_output_is_complete_and_counts_toward_generation_budget → engine.generate_steps:460, test_tool_failure_does_not_inject_output_or_stop_generation → Engine(ScriptedModel(), ByteTokenizer()).generate_batch:482, run → engine.generate_batch:508, run → engine.generate_steps:509, test_num_samples_count → engine.generate_batch:544, test_different_seeds_introduce_variation_when_temperature_nonzero → engine.generate_batch:557, test_all_candidates_end_on_first_token_without_decode_cache → Engine(model, ByteTokenizer()).generate_steps:579, test_generate_batch_fixed_mode_does_not_treat_terminal_ids_as_stop → Engine(model, ByteTokenizer()).generate_batch:595, test_early_ended_candidate_freezes_while_other_continues → Engine(model, ByteTokenizer()).generate_steps:623, test_all_candidates_reach_length_without_extra_forward → Engine(model, ByteTokenizer()).generate_steps:638, test_forced_terminal_in_one_candidate_does_not_end_other → Engine(CountingModel(), ByteTokenizer()).generate_steps:669, test_single_sample_reuses_one_cache_and_prefill_observer_runs_once → Engine(CountingModel(), ByteTokenizer()).generate_steps:698, test_invalid_sampling_config_rejected_before_model_forward → Engine(model, ByteTokenizer()).generate_steps:765, test_generate_batch_metadata_keeps_terminal_and_forced_tokens → Engine(CountingModel(next_token=260), ByteTokenizer()).generate_batch:872, test_phase_observer_sees_prefill_first_sample_and_cache_copy → Engine(CountingModel(), ByteTokenizer()).generate_steps:891`

### tests/test_eval_buckets.py

定义 `get_device:23, __call__:26, test_target_attribution_uses_shifted_position_and_scored_mask:32, get_bos_token_id:67, encode:70, get_device:76, __call__:79, test_real_packed_parquet_grouped_overall_matches_existing_bpb:86, test_base_eval_breakdown_cli_publishes_checkpoint_bound_artifact:115, test_remote_rank_failure_reaches_all_after_local_evaluation:156, report_remote_failure:160, _gloo_grouped_failure_worker:169, __call__:174, failing_batches:180, test_two_rank_local_failures_are_reported_to_both_ranks:201, test_cuda_grouped_bpb_matches_cpu_on_reused_loader_buffers:213, run:220, test_grouped_val_loader_allows_empty_rank_without_changing_train_policy:236`

### tests/test_execution.py

定义 `test_happy_path:14, test_exception_is_captured:20, test_zero_system_exit_remains_successful_generic_execution:26, test_timeout_kills_infinite_loop:30, test_memory_limit:38, test_destructive_functions_disabled:52, test_stdin_disabled:57, test_writes_go_to_tempdir:62, test_environment_is_scrubbed:68, test_tricky_string_content:77, test_fresh_globals:84`

调用 `test_happy_path → execute_code:15, test_exception_is_captured → execute_code:21, test_zero_system_exit_remains_successful_generic_execution → execute_code:27, test_timeout_kills_infinite_loop → execute_code:32, test_memory_limit → execute_code:40, test_destructive_functions_disabled → execute_code:53, test_stdin_disabled → execute_code:58, test_writes_go_to_tempdir → execute_code:63, test_environment_is_scrubbed → execute_code:71, test_tricky_string_content → execute_code:80, test_fresh_globals → execute_code:86`

### tests/test_experiment_comparison.py

定义 `run:8, test_paired_ablation_reports_differences_and_exploratory_scope:24, test_ablation_rejects_changed_controls_or_multiple_factors:34`

### tests/test_exposure_audit.py

定义 `_document:6, test_successful_exposures_are_idempotent_and_resume_rewinds:21, test_local_empty_successful_step_and_identity_checks:52, test_rejected_or_failed_attempts_do_not_create_exposures:68, test_stage_report_counts_retries_and_read_only_rejections_atomically:84, test_stage_report_distinguishes_repeated_exposures_from_distinct_updates:133`

### tests/test_fixed_eval.py

定义 `_case:27, _write_suite:37, test_pinned_suite_exact_overlap_and_domain_reports:43, test_suite_bytes_and_schema_are_enforced:72, test_suite_rejects_repeated_prompts_and_nonfinite_answers:95, test_train_hash_inputs_and_protocol_identity:110, test_train_hash_scan_rejects_null_hashes_in_declared_columns:140, test_fixed_eval_cli_pins_assistant_projection_in_protocol:157, test_scoring_rules_are_explicit:198, test_versioned_task_rules_report_strict_and_normalized_separately:206, test_versioned_scoring_rule_schema_rejects_unknown_and_bad_decimal:231, test_free_generation_accuracy_groups_by_original_question_bytes:241, test_generation_scores_only_assistant_text_with_tool_provenance:263, encode_special:265, decode:269, generate_steps:273, test_unfinished_tool_call_is_counted_as_failure:313, encode_special:315, decode:318, generate_steps:322, test_forced_output_start_does_not_count_as_tool_success:330, encode_special:332, decode:335, generate_steps:339, test_generation_diagnostics_keep_failed_answer_in_denominator:354, test_split_audit_binds_manifest_and_requires_pass:368, test_pairwise_comparison_aligns_ids_and_clusters_families:413, test_episode_gold_history_is_validated_and_grouped:437`

调用 `test_scoring_rules_are_explicit → score_completion:199, test_scoring_rules_are_explicit → score_completion:200, test_scoring_rules_are_explicit → score_completion:201, test_scoring_rules_are_explicit → score_completion:202, test_scoring_rules_are_explicit → score_completion:203, test_generation_scores_only_assistant_text_with_tool_provenance → collect_generation:292, test_unfinished_tool_call_is_counted_as_failure → collect_generation:326, test_forced_output_start_does_not_count_as_tool_success → collect_generation:346`

### tests/test_fp8_numerics.py

定义 `small_config:15, test_shape_inventory_uses_actual_model_modules_and_base_filter:22, test_paired_cases_are_reproducible_and_cover_extremes:35, test_scale_diagnostics_does_not_mutate_input_or_training_graph:46, test_error_stats_zero_reference_and_nonfinite_are_explicit:62, test_thresholds_are_explicit_and_all_three_outputs_required:73, test_judge_rejects_bad_fp8_even_when_only_one_output_exceeds_limit:88, test_cpu_control_report_cannot_claim_fp8_acceptance:101`

### tests/test_generation_config.py

定义 `_resolve:12, test_entry_defaults_are_preserved:25, test_pure_override:32, test_explicit_cli_overrides_file_without_resetting_other_values:40, test_invalid_config_is_rejected_before_model_init:71, test_same_engine_tokens_and_sampling_masks_for_legacy_kwargs_and_explicit_config:79`

调用 `test_same_engine_tokens_and_sampling_masks_for_legacy_kwargs_and_explicit_config → engine.generate_batch:90, test_same_engine_tokens_and_sampling_masks_for_legacy_kwargs_and_explicit_config → engine.generate_batch:92`

### tests/test_gsm8k_reward.py

定义 `_conversation:8, test_final_answer_parser_accepts_numeric_format_variants:15, test_reward_distinguishes_wrong_answer_from_invalid_reference:23`

调用 `test_final_answer_parser_accepts_numeric_format_variants → extract_answer:16, test_final_answer_parser_accepts_numeric_format_variants → extract_answer:17, test_final_answer_parser_accepts_numeric_format_variants → extract_answer:18, test_final_answer_parser_accepts_numeric_format_variants → extract_answer:19, test_final_answer_parser_accepts_numeric_format_variants → extract_answer:20, test_reward_distinguishes_wrong_answer_from_invalid_reference → task.reward:26, test_reward_distinguishes_wrong_answer_from_invalid_reference → task.reward:27, test_reward_distinguishes_wrong_answer_from_invalid_reference → task.reward:28, test_reward_distinguishes_wrong_answer_from_invalid_reference → task.reward:29, test_reward_distinguishes_wrong_answer_from_invalid_reference → task.reward:31`

### tests/test_hardware_metrics.py

定义 `test_known_bf16_roof_has_provenance_and_unknown_or_fp32_is_unavailable:8, test_missing_peak_produces_unavailable_utilization:21, test_training_memory_components_count_live_parameter_gradient_and_state_storage:28, test_training_memory_components_resolves_the_current_cuda_device:41`

### tests/test_infer_bench.py

定义 `test_build_prompt_has_exact_requested_length:11, test_build_prompt_grows_until_actual_encoding_is_long_enough:20, __init__:22, get_bos_token_id:25, encode:28, test_build_prompt_rejects_invalid_length:42, make_step:47, __init__:59, generate_steps:64, fake_cuda:70, test_mixed_completion_counts_only_active_rows:77, test_fixed_mode_is_explicitly_synthetic:100, test_all_rows_end_on_first_frame_has_no_decode_metric:115, test_prefill_events_bracket_exactly_one_engine_forward:130, __init__:134, record:137, elapsed_time:140, generate_steps:144, actual_forward:145`

### tests/test_isolated_attention_preflight.py

定义 `test_sigint_reaps_real_isolated_worker:18, test_auto_failed_candidates_use_distinct_real_worker_pids:69, test_cuda_parent_only_loads_backend_after_child_passes:87, child:90, load:95, test_explicit_backend_failure_does_not_try_another_candidate:112, child:115, test_all_ranks_must_pass_same_candidate_before_parent_load:128, child:131, gather:136, test_worker_cleanup_failure_aborts_all_ranks_without_fallback:157, child:160, gather:164, test_mismatched_rank_configuration_fails_before_workers_start:181, test_gpt_configures_sdpa_from_a_real_isolated_cuda_probe:193, test_full_context_uses_bounded_real_cuda_probe:216`

调用 `test_sigint_reaps_real_isolated_worker → subprocess.Popen:38`

### tests/test_kv_cache_gpt.py

定义 `model:13, make_cache:32, cache_state:45, assert_cache_unchanged:52, test_model_rejects_incompatible_cache_before_writing:69, test_model_rejects_invalid_cache_state_before_writing:84, test_model_rejects_mixed_batch_positions_and_targets_before_writing:94, test_rope_overflow_keeps_cache_unchanged:114, test_cached_forward_validates_shared_position_once:130, count_validation:135, test_single_token_uncached_prompt_matches_cache_and_generate:147, test_cached_forward_capacity_overflow_keeps_state_unchanged:158, test_later_unsupported_fa2_torch_window_rejects_before_first_layer:169, unexpected_backend_call:175, test_chunked_and_single_token_cached_logits_match_full_sequence:188, test_reset_reused_batched_cache_matches_a_fresh_full_forward:210, test_chunked_cache_state_matches_each_full_prefix_across_short_window:222, test_last_logits_projects_only_the_final_position:247, record_projection:253, test_none_updates_cache_and_smear_before_following_decode:268, record_projection:278, test_invalid_logits_modes_reject_before_cache_mutation:298, test_none_requires_a_kv_cache:310, test_prefill_flops_account_for_last_position_projection:318`

调用 `test_single_token_uncached_prompt_matches_cache_and_generate → model.generate:152`

### tests/test_loss_eval.py

定义 `__init__:16, get_device:20, __call__:23, test_bpb_rejects_empty_budget_and_global_zero_bytes:30, test_bpb_keeps_rank_with_zero_local_bytes_in_global_evaluation:40, add_other_rank:44, gather_success:50, test_bpb_passes_document_boundaries_to_model:61, test_bpb_accepts_noncontiguous_targets_and_token_losses:71, test_bpb_ignores_nonfinite_unscored_loss_but_rejects_scored_loss:81, __init__:83, __call__:87, test_bpb_fails_all_ranks_for_remote_nonfinite_loss:98, remote_failure:104, get_device:119, __call__:122, test_sft_metrics_report_text_and_stop_targets_separately:126, test_sft_stop_accuracy_reduces_only_eos_rows:143, get_device:161, __call__:164, argmax:171, test_sft_metrics_reject_global_zero_targets:193, test_sft_metrics_skips_fully_ignored_validation_placeholders:200, __init__:202, __call__:205, test_sft_metrics_rejects_invalid_ignored_target_even_without_forward:222, test_sft_metrics_reject_nonfinite_supervised_loss:229, __call__:231, test_sft_metrics_count_unique_examples_tasks_and_answer_span:241, test_sft_metrics_marks_missing_answer_mask_as_unavailable:260, test_sft_metrics_rejects_answer_mask_on_ignored_target:270, __init__:279, __call__:284, __init__:292, __call__:296, _distributed_eval_failure_worker:303, test_two_rank_evaluation_failures_are_shared_without_hanging:342, _distributed_finite_bpb_worker:352, test_two_rank_bpb_stops_after_uneven_iterator_exhaustion:365, _distributed_sparse_sft_worker:376, __call__:381, test_two_rank_sft_stop_counts_include_sparse_and_empty_local_batches:403`

### tests/test_lr_policy.py

定义 `_model:25, test_smear_peak_respects_scalar_lr_and_batch_scaling:35, test_zero_learning_rates_freeze_every_parameter:43, test_legacy_optimizer_restore_retains_its_committed_peak:58, _packer:68, test_finite_admission_budget_is_independent_of_rejection_order:74, render:79, test_admission_reuse_and_packer_resume_do_not_render_again:102, fail:112, test_admission_budget_combines_disjoint_rank_partitions:126, test_admission_rejects_mutated_cache_and_cleans_failed_stage:143, fail:154, test_admission_recomputes_logical_fingerprint_even_if_file_checksum_is_updated:166, test_admission_never_reads_wal_rows_outside_verified_main_database:184, _tokenizer:215, test_real_finite_sft_uses_fixed_admitted_budget_and_resumes_exactly:223`

### tests/test_mix_calibration.py

定义 `test_exact_observed_fractions_and_uncapped_target_projection:14, test_capped_weights_zero_support_and_repeat_risk_are_reported:30, test_invalid_or_unsupported_measurements_fail:55, test_rank_audit_aggregation_deduplicates_samples_globally:60, packed:61, test_cli_reads_committed_base_checkpoint_counts:93, test_frozen_recipe_applies_deterministically_with_physical_cap:108, test_content_exposure_merges_same_conversation_not_shared_answer:136`

### tests/test_model_config.py

定义 `_config:16, _save:23, test_legacy_normalization_is_explicit_and_nonmutating:33, test_invalid_model_config_is_rejected_before_construction:55, test_canonical_config_and_fp8_export_round_trip:63, test_config_tampering_is_detected_before_weight_load:86, test_envelope_detects_mismatches_during_selection_and_restore:98, test_historical_v2_reconstructs_the_same_logits_and_reports_no_binding:123, test_new_config_requires_all_fields_and_duplicate_json_keys_are_rejected:153, test_window_cost_estimates_match_visible_attention_keys:166, test_full_attention_training_estimate_keeps_existing_formula:206`

调用 `test_canonical_config_and_fp8_export_round_trip → torch.load:67, test_envelope_detects_mismatches_during_selection_and_restore → torch.load:110, test_historical_v2_reconstructs_the_same_logits_and_reports_no_binding → torch.load:137`

### tests/test_model_optimization_config.py

定义 `test_embedding_precision_controls_wte_ve_and_moments:20, test_flops_estimate_is_stable_after_fp8_linear_conversion:34, test_two_layer_backout_uses_the_configured_block_output:51, test_single_layer_disables_backout_and_zero_adamw_decay_is_explicit:74, test_ffn_window_and_precision_roundtrip_across_stages:88`

### tests/test_offline_preflight.py

定义 `test_offline_switch_configures_library_network_guards:23, test_offline_download_uses_cache_and_fails_before_network:35, test_download_publishes_complete_file_and_discards_failed_stage:46, good_response:50, read:62, test_offline_task_cache_checks_identity_and_missing_shards:73, test_online_task_download_commits_manifest_after_shards:94, response:100, test_cached_eval_archive_extracts_without_network:114, test_tiktoken_cache_miss_is_blocked_offline:128, fake_get_encoding:134, test_offline_fa3_reads_cache_without_hub_probe:143, fail_probe:149, test_disk_preflight_uses_output_mount_and_reports_estimate:164, disk_usage:167, test_preflight_offline_aggregates_independent_missing_resources:181, test_preflight_offline_accepts_complete_local_resources:197, test_preflight_offline_keeps_online_loading_lazy:230, test_fa3_preflight_only_inspects_local_cache:237, install_kernel:240`

### tests/test_optim.py

定义 `make_params_and_groups:30, rand:33, test_adamw_matches_torch_reference:48, test_determinism:64, test_convergence:80, distances:86, test_muon_update_is_orthogonalized:99`

### tests/test_optimization_experiments.py

定义 `candidate:14, test_candidate_records_actual_width_ffn_and_lr_multipliers:22, test_gqa_rejects_nondivisible_query_heads:36, test_candidate_input_and_rope_head_validation:41, test_candidate_count_is_bounded_before_model_construction:49, test_optimizer_storage_reports_initialized_state_dtype:60`

### tests/test_optimization_hotspot_bench.py

定义 `test_document_mask_keeps_reused_ids_in_separate_segments:8, test_cpu_synthetic_report_identifies_its_scope:19`

### tests/test_optimization_preflight.py

定义 `success:21, test_tightest_rank_controls_batch_admission:27, test_auto_runtime_failure_retries_sdpa_in_a_new_launch:37, runner:40, test_explicit_backend_and_oom_never_retry_in_same_process:59, runner:62, test_attention_probe_oom_retries_sdpa_only_in_new_worker:78, runner:81, test_mixed_rank_backends_are_not_admitted:100, runner:101, test_independent_documents_report_effective_segmented_sdpa:115, runner:116, test_isolated_launch_collects_each_rank_and_uses_torchrun_for_multigpu:131, __init__:135, communicate:141, test_timeout_kills_process_group:161, __init__:168, communicate:171, wait:174, test_cuda_faults_are_reported_without_reusing_the_worker:187, test_inner_attention_timeout_leaves_margin_for_nccl_collective:193, test_disposable_gpu_worker_probes_directly_without_nested_process:200, direct_resolver:211, test_recommendation_binds_batch_and_backend_from_same_trial:229, fake_probe:230`

调用 `communicate → subprocess.TimeoutExpired:172`

### tests/test_optimization_profile.py

定义 `test_budget_guard_reserve_and_resume_accounting:14, test_budget_guard_rejects_exhausted_budget:32, test_profiler_close_without_completed_step:37, test_profiler_trace_covers_successful_optimizer_steps:46, test_phase_profile_records_spans_and_summarizes_slowest_rank:65, test_phase_profile_combines_microbatches_and_reports_incomplete_steps:89, test_phase_profile_bounds_train_sampling_but_keeps_later_save:112, test_profiler_trace_covers_real_cuda_updates:122, test_event_summary_separates_steady_step_and_end_to_end_time:140`

### tests/test_optimizer_gradient_policy.py

定义 `_make_optimizer:18, _without_fused_updates:35, capture_adamw:39, capture_muon:43, _distributed_worker:52, test_two_rank_global_norm_clip_and_preupdate_rejection:123, test_invalid_later_group_leaves_all_parameters_and_optimizer_state_untouched:131, test_single_rank_norm_and_clip_use_one_scalar_read:142, count_item:152, test_single_rank_nonfinite_gradient_rejected_before_update:169, test_invalid_clip_threshold_rejected:182`

### tests/test_precision_compare.py

定义 `test_identical_full_vocabulary_distribution_has_zero_kl_and_no_flip:18, test_small_margin_flip_is_counted_separately_from_topk_overlap:28, test_nonfinite_logits_and_invalid_policy_fail_before_reporting:44, test_single_checkpoint_pair_uses_pinned_fixed_suite:56`

### tests/test_precision_matrix.py

定义 `_source:38, _worker_prepare:52, _restore_rng:74, _worker_train:81, _worker_main:137, _run_worker:146, _assert_tree_equal:160, _check_variant:175, test_cpu_fp32_loss_update_generation_and_process_resume:211, test_cuda_fp32_bf16_loss_update_generation_and_process_resume:218`

调用 `_worker_train → tokenizer.render_for_completion:113, _worker_train → Engine(model, tokenizer).generate_batch:117, _run_worker → subprocess.run:151, _check_variant → torch.load:199, _check_variant → torch.load:200`

### tests/test_precision_policy.py

定义 `tiny_model:14, test_cpu_auto_policy_ignores_cuda_availability:24, test_strict_fp32_disables_tf32:33, test_unsupported_cuda_bf16_is_rejected:48, test_explicit_model_dtype_controls_cache_and_muon_policy:56, test_muon_bf16_momentum_can_warm_start_fp32_without_changing_precision_policy:69, test_eval_linear_residency_preserves_logits_and_sensitive_parameters:83, test_eval_weight_conversion_rejects_training_model:102, test_fp8_preflight_reports_cpu_rejection_and_input_policy:108, test_attention_auto_stops_after_kernel_probe_failure:116, resolve:118, probe:125, test_fp8_preflight_exercises_real_cuda_kernel:145, test_sdpa_preflight_exercises_actual_cuda_gqa_and_cache:157`

### tests/test_provenance_cache.py

定义 `_write:10, _trace_reads:19, __init__:24, __getattr__:27, __enter__:30, __exit__:33, iter_batches:36, test_large_python_metadata_stays_compact_and_is_decoded_once:47, test_oversized_metadata_spills_once_and_closes_on_eviction:63, test_spill_fixed_batches_preserve_arbitrary_input_batch_boundaries:81, test_spill_read_failure_closes_temporary_file:93, opened:100, test_provenance_cache_rejects_mutated_source:112, test_loader_close_closes_provenance_spill:124, __init__:132, get_bos_token_id:137, encode:140`

### tests/test_reasoning_corpus.py

定义 `test_reasoning_publication_is_deterministic_and_sealed:12, test_sealed_multiturn_episode_binds_complete_prior_answers:44, test_bound_loader_refuses_modified_bytes_without_touching_the_other_bundle:68, _purchase_row:96, test_verifier_recomputes_results_instead_of_trusting_matching_final_answer:101, test_verifier_accepts_a_different_grounded_purchase_derivation:118, test_verifier_requires_identifying_the_draft_error_and_rejects_loose_numeric_scoring:142`

调用 `test_sealed_multiturn_episode_binds_complete_prior_answers → score_completion:56, test_verifier_recomputes_results_instead_of_trusting_matching_final_answer → score_completion:104, test_verifier_recomputes_results_instead_of_trusting_matching_final_answer → score_completion:109, test_verifier_recomputes_results_instead_of_trusting_matching_final_answer → score_completion:114, test_verifier_accepts_a_different_grounded_purchase_derivation → score_completion:130, test_verifier_accepts_a_different_grounded_purchase_derivation → score_completion:132, test_verifier_accepts_a_different_grounded_purchase_derivation → score_completion:138, test_verifier_requires_identifying_the_draft_error_and_rejects_loose_numeric_scoring → score_completion:146, test_verifier_requires_identifying_the_draft_error_and_rejects_loose_numeric_scoring → score_completion:149, test_verifier_requires_identifying_the_draft_error_and_rejects_loose_numeric_scoring → score_completion:152, test_verifier_requires_identifying_the_draft_error_and_rejects_loose_numeric_scoring → score_completion:153`

### tests/test_reasoning_protocol.py

定义 `tokenizer:15, _messages:19, test_render_labels_body_format_end_and_tool_provenance:23, _generation:50, test_structured_parser_buffers_and_retains_tokens_without_accepting_truncation:59, test_eval_uses_exact_generated_history_and_keeps_failed_turns:78, generate_steps:87`

调用 `test_render_labels_body_format_end_and_tool_provenance → tokenizer.render_for_completion:47`

### tests/test_reasoning_run.py

定义 `test_smoke_and_pilot_use_the_config_loader:11, test_heldout_exact_match_in_base_train_is_rejected:21, test_finite_gate_reports_nested_optimizer_state:29`

### tests/test_reasoning_weighted_distributed.py

定义 `_batches:14, _worker:25, capture:54, test_weighted_objective_accumulation_with_unequal_ranks_and_empty_peer:65`

### tests/test_regional_sft.py

定义 `test_region_cache_packing_and_pending_state:22, open_packer:27, test_fixed_step_ranks_share_admission_after_epoch_reshuffle:62, packer:64, test_weighted_global_split_and_locally_masked_rank_have_expected_gradient:83, test_regional_ce_matches_dense_sparse_forward_and_gradients:117, test_regional_eval_keeps_native_metrics_and_reports_missing_regions:143, get_device:145, __call__:148`

### tests/test_run_identity.py

定义 `test_source_snapshot_is_recoverable_and_excludes_data_and_secrets:9, test_resume_keeps_run_id_and_creates_new_attempt:44, test_task_fingerprint_preserves_manifest_shard_order:58`

### tests/test_runtime_consistency.py

定义 `_signature:13, _two_rank_worker:25, test_two_rank_mixed_policy_rejected_on_both_ranks:62, test_single_rank_returns_checked_json_signature:66, test_single_rank_invalid_signature_rejected:79`

### tests/test_sft_answer_span.py

定义 `__init__:7, encode:10, decode_single_token_bytes:14, test_answer_mask_marks_token_overlapping_numeric_answer_not_marker:18, test_answer_mask_includes_boundary_crossing_token_and_rejects_bad_alignment:26`

### tests/test_sft_early_stopping.py

定义 `metrics:12, test_early_stopping_counts_only_qualified_unique_evaluations:20, test_early_stopping_rejects_nonfinite_and_unverified_metrics:43`

### tests/test_sft_trajectory.py

定义 `_run:42, _updates:60, _assert_identical:73, test_sft_uninterrupted_and_process_resumed_two_updates_are_identical:92`

调用 `_run → subprocess.run:52`

### tests/test_sparse_lm_head.py

定义 `model:11, test_sparse_projection_matches_dense_loss_and_gradients:24, test_sparse_projection_falls_back_when_capacity_is_too_small:41, test_all_masked_window_has_zero_loss_and_connected_gradients:51, test_sparse_projection_rejects_invalid_capacity:63, test_sparse_projection_compiles_without_graph_break:70`

### tests/test_tasks.py

定义 `__init__:21, num_examples:26, get_example:29, test_task_full:33, test_task_slicing:40, test_sliced_task_cannot_read_adjacent_examples:51, test_task_split_views_cannot_cross_into_adjacent_partitions:65, test_mixture_covers_all_examples_deterministically:73, test_mixture_oversampling:87, test_hub_dataset_rows:93, test_hub_dataset_shuffle_matches_numpy:100, test_render_mc_letter_binding:111, test_lccc_reads_row_groups_and_keeps_complete_replies:118, test_lccc_decisions_trace_tail_trim_and_rejections:136, test_humaneval_requires_tests_to_finish:178`

调用 `test_humaneval_requires_tests_to_finish → task.evaluate:188`

### tests/test_tok_train_provenance.py

定义 `test_tokenizer_training_binds_sources_quotas_and_refuses_overwrite:16, _shard:69, test_empty_sample_is_rejected_before_training_or_publication:76, unexpected_training:81, test_reuse_rejects_a_manifest_claiming_an_empty_sample:93, test_training_does_not_publish_an_unloadable_oversized_merge:112, test_ordered_shard_identity_matches_actual_sampler_and_portable_roots:125, digest:147, test_sampler_source_fallback_and_length_delimited_stream:164, test_training_identity_rechecks_python_version_and_sampling_before_reuse:183`

调用 `test_tokenizer_training_binds_sources_quotas_and_refuses_overwrite → subprocess.run:32, test_tokenizer_training_binds_sources_quotas_and_refuses_overwrite → subprocess.run:51, test_tokenizer_training_binds_sources_quotas_and_refuses_overwrite → subprocess.run:64`

### tests/test_token_cache_reader.py

定义 `__init__:17, to_snapshot_bytes:20, get_bos_token_id:23, get_vocab_size:26, get_encoding_versions:29, encode:32, token_cache_fixture:38, test_cached_documents_match_online_encoding_by_physical_row_group:65, test_cache_reader_rejects_mutated_bytes_and_tokenizer:91, test_cache_reader_requires_exact_parquet_path_order:104, test_cache_reader_rejects_files_changed_after_verification:114, test_concurrent_cache_builds_do_not_both_tokenize:133, instrumented:139, build:143, test_repeated_validation_readers_reuse_full_verification:157, verify:163, test_validation_reuse_rechecks_every_split_and_binding_file:179, test_verification_reuse_detects_extra_directory_members:210, test_verification_reuse_rechecks_tokenizer_and_recent_files:224, verify:231, test_binding_change_during_full_verification_is_not_cached:247, mutate_after_verify:253`

### tests/test_tokenizer.py

定义 `tokenizer:47, legacy_tokenizer:53, test_vocab_size:65, test_encode_decode_roundtrip:69, test_decode_stream_buffers_incomplete_utf8:75, test_special_tokens:92, test_fixed_special_ids_preserve_bpe_merge_order:111, test_encode_prepend_append:121, test_encode_batch:128, test_encode_rejects_invalid_boundaries:137, test_batch_empty_inputs_and_thread_counts:142, test_regex_boundaries_survive_saving_for_inference:154, test_snapshot_rebuilds_tokenizer_with_canonical_order:173, test_historical_pickle_requires_explicit_trust_and_preserves_ids:193, test_snapshot_rejects_unknown_version:231, test_snapshot_rejects_duplicate_ids:238, test_snapshot_checks_duplicate_json_keys_and_vocab_size_before_decoding:246, test_snapshot_limits_are_shared_between_memory_and_disk:256, test_unapproved_pattern_requires_independently_bound_sha:265, test_token_byte_lengths_come_from_the_active_encoding:287, test_render_conversation_masks:303, test_render_conversation_system_message_merged:324, test_leading_system_messages_are_preserved_in_order:337, test_invalid_conversation_structure_raises_value_error:357, test_encoder_preserves_unicode_and_literal_control_markers:362, test_literal_markers_do_not_change_chat_controls_or_supervision:375, signature:380, test_sft_length_policy_keeps_complete_replies_and_counts_dropped_tokens:406, test_render_lccc_truncates_to_complete_reply:420, test_render_conversation_tool_parts:436, test_render_conversation_truncation:458, test_render_for_completion:467, test_completion_can_preserve_a_generated_empty_history_turn:480, test_render_for_completion_can_preserve_long_fixed_eval_prompt:488, test_completion_preflight_preserves_latest_turn_and_reserves_the_output_budget:507, test_cli_first_turn_matches_completion_renderer_token_by_token:532, test_cli_system_prefix_matches_completion_renderer_token_by_token:541, test_cli_multiturn_prefix_matches_completion_renderer_token_by_token:553, test_cli_system_multiturn_prefix_matches_completion_renderer_token_by_token:569, test_cli_tool_prefix_matches_completion_renderer_token_by_token:587, test_cli_next_turn_preserves_generated_special_tokens:610`

调用 `test_render_for_completion → tokenizer.render_for_completion:472, test_completion_can_preserve_a_generated_empty_history_turn → tokenizer.render_for_completion:483, test_render_for_completion_can_preserve_long_fixed_eval_prompt → tokenizer.render_for_completion:493, test_render_for_completion_can_preserve_long_fixed_eval_prompt → tokenizer.render_for_completion:494, test_render_for_completion_can_preserve_long_fixed_eval_prompt → tokenizer.render_for_completion:498, test_render_for_completion_can_preserve_long_fixed_eval_prompt → tokenizer.render_for_completion:499, test_completion_preflight_preserves_latest_turn_and_reserves_the_output_budget → tokenizer.render_for_completion:517, test_cli_first_turn_matches_completion_renderer_token_by_token → tokenizer.render_for_completion:537, test_cli_first_turn_matches_completion_renderer_token_by_token → tokenizer.render_next_turn:538, test_cli_system_prefix_matches_completion_renderer_token_by_token → tokenizer.render_for_completion:547, test_cli_system_prefix_matches_completion_renderer_token_by_token → tokenizer.render_next_turn:548, test_cli_multiturn_prefix_matches_completion_renderer_token_by_token → tokenizer.render_for_completion:559, test_cli_multiturn_prefix_matches_completion_renderer_token_by_token → tokenizer.render_next_turn:564, test_cli_system_multiturn_prefix_matches_completion_renderer_token_by_token → tokenizer.render_for_completion:576, test_cli_system_multiturn_prefix_matches_completion_renderer_token_by_token → tokenizer.render_next_turn:581, test_cli_tool_prefix_matches_completion_renderer_token_by_token → tokenizer.render_for_completion:598, test_cli_tool_prefix_matches_completion_renderer_token_by_token → tokenizer.render_next_turn:603, test_cli_next_turn_preserves_generated_special_tokens → tokenizer.render_next_turn:611, test_cli_next_turn_preserves_generated_special_tokens → tokenizer.render_next_turn:620, test_cli_next_turn_preserves_generated_special_tokens → tokenizer.render_next_turn:622`

### tests/test_training_config.py

定义 `test_head_layout_preserves_model_width:18, test_head_layout_rejects_incompatible_gqa_before_model_creation:22, test_accumulation_plan_counts_global_tokens:27, test_accumulation_plan_suggests_nearby_valid_batch_sizes:31, test_accumulation_plan_rejects_nonpositive_effective_dimensions:39, test_distributed_launch_checks_complete_valid_rank_tuple:44, test_sft_context_can_be_shorter_than_checkpoint_capacity:55, test_base_rejects_bad_schedule_before_allocating_model:76, to_snapshot_bytes:86, get_vocab_size:89, get_special_tokens:92, decode_single_token_bytes:95`

调用 `test_base_rejects_bad_schedule_before_allocating_model → runpy.run_module:106`

### tests/test_training_launchers.py

定义 `launch:17, run:46, test_failed_base_stops_launcher_and_never_records_completion:56, test_launcher_binds_stages_to_the_new_run_and_verified_steps:67, test_compute_presets_keep_final_validation_budget_without_periodic_bpb:86, test_rl_launch_routes_explicit_checkpoint_without_pretraining_dataset:102, test_sweep_uses_structured_metrics_and_effective_batch:109`

调用 `run → subprocess.run:47`

### tests/test_training_stats.py

定义 `unexpected_rank_reduction:4, test_reports_keep_warmup_progress_and_consume_stable_samples:8, test_resumed_process_starts_a_new_warmup:26, test_summary_excludes_compilation_on_any_rank_and_sums_step_maxima:41, max_across_ranks:49`

### tests/test_update_diagnostics.py

定义 `test_update_probe_reports_sampled_ratio_and_nonfinite_parameter:7, test_noncontiguous_parameter_is_reread_after_update:23`

- `uv.lock`
