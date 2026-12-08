# 运行入口清单

基线 `1bd8e53` 有 378 个跟踪文件。Python AST 解析覆盖 257 个非测试模块，发现 93 个命令行或 Shell 入口。参数数量为静态发现的 `add_argument` 调用数，共用解析器和动态配置可能另有参数。

此表记录静态入口和已知执行证据。未逐一执行功能路径的条目标为静态发现。

| 文件 | 功能分组 | 入口模块 | 静态参数数 | 状态 |
| --- | --- | --- | ---: | --- |
| `acquisition/download_workbook_datasets.py` | `acquisition` | `acquisition.download_workbook_datasets` | 5 | 静态发现 |
| `chat/chat_cli.py` | `chat` | `chat.chat_cli` | 15 | 静态发现 |
| `chat/serve_http.py` | `chat` | `chat.serve_http` | 44 | 静态发现 |
| `data/acquisition/download_hf_dataset_full.py` | `data/acquisition` | `data.acquisition.download_hf_dataset_full` | 14 | 静态发现 |
| `data/acquisition/download_workbook_datasets.py` | `data/acquisition` | `data.acquisition.download_workbook_datasets` | 10 | 静态发现 |
| `data/base/clean_pretrain_jsonl.py` | `data/base` | `data.base.clean_pretrain_jsonl` | 5 | 静态发现 |
| `data/base/dialogue_language_evaluation.py` | `data/base` | `data.base.dialogue_language_evaluation` | 4 | 静态发现 |
| `data/base/dialogue_profile.py` | `data/base` | `data.base.dialogue_profile` | 5 | 静态发现 |
| `data/base/measure_dialogue_packing.py` | `data/base` | `data.base.measure_dialogue_packing` | 11 | 静态发现 |
| `data/base/prepare_base_dialogue.py` | `data/base` | `data.base.prepare_base_dialogue` | 13 | 静态发现 |
| `data/base/prepare_fim_data.py` | `data/base` | `data.base.prepare_fim_data` | 7 | 静态发现 |
| `data/base/prepare_pretrain_data.py` | `data/base` | `data.base.prepare_pretrain_data` | 20 | 真实语料转换 |
| `data/base/profile_base_dialogue.py` | `data/base` | `data.base.profile_base_dialogue` | 34 | 静态发现 |
| `data/base/sample_lccc.py` | `data/base` | `data.base.sample_lccc` | 7 | 静态发现 |
| `data/base/semantic_dialogue_audit.py` | `data/base` | `data.base.semantic_dialogue_audit` | 8 | 静态发现 |
| `data/rl/prepare_rl_parquet.py` | `data/rl` | `data.rl.prepare_rl_parquet` | 3 | 静态发现 |
| `data/sft/build_rejection_distillation_sft.py` | `data/sft` | `data.sft.build_rejection_distillation_sft` | 13 | 静态发现 |
| `data/sft/build_verifiable_sft_mixture.py` | `data/sft` | `data.sft.build_verifiable_sft_mixture` | 5 | 静态发现 |
| `data/sft/prepare_dialogue_sft.py` | `data/sft` | `data.sft.prepare_dialogue_sft` | 6 | 静态发现 |
| `data/sft/prepare_math_sft.py` | `data/sft` | `data.sft.prepare_math_sft` | 5 | 静态发现 |
| `data/sft/prepare_sft_parquet.py` | `data/sft` | `data.sft.prepare_sft_parquet` | 5 | 静态发现 |
| `data/sft/prepare_tool_sft.py` | `data/sft` | `data.sft.prepare_tool_sft` | 2 | 静态发现 |
| `data/tasks/prepare_task_data.py` | `data/tasks` | `data.tasks.prepare_task_data` | 6 | 静态发现 |
| `launchers/3090.sh` | `launchers` | `shell` | -- | 静态发现 |
| `launchers/4060.sh` | `launchers` | `shell` | -- | 静态发现 |
| `launchers/a800.sh` | `launchers` | `shell` | -- | 静态发现 |
| `launchers/miniseries.sh` | `launchers` | `shell` | -- | 静态发现 |
| `launchers/runcpu.sh` | `launchers` | `shell` | -- | 静态发现 |
| `launchers/scaling_laws.sh` | `launchers` | `shell` | -- | 静态发现 |
| `launchers/speedrun.sh` | `launchers` | `shell` | -- | 静态发现 |
| `quantization/__main__.py` | `quantization` | `quantization` | 5 | 静态发现 |
| `scripts/base/base_optimization_ab.py` | `scripts/base` | `scripts.base.base_optimization_ab` | 21 | 静态发现 |
| `scripts/base/base_train.py` | `scripts/base` | `scripts.base.base_train` | 113 | BASE 实际训练与恢复 |
| `scripts/base/bf16_linear_ab.py` | `scripts/base` | `scripts.base.bf16_linear_ab` | 20 | CUDA 性能探针 |
| `scripts/checkpoint/checkpoint_export_plan.py` | `scripts/checkpoint` | `scripts.checkpoint.checkpoint_export_plan` | 10 | 静态发现 |
| `scripts/checkpoint/checkpoint_layout.py` | `scripts/checkpoint` | `scripts.checkpoint.checkpoint_layout` | 10 | 静态发现 |
| `scripts/checkpoint/checkpoint_manifest.py` | `scripts/checkpoint` | `scripts.checkpoint.checkpoint_manifest` | 8 | 静态发现 |
| `scripts/checkpoint/checkpoint_materialize.py` | `scripts/checkpoint` | `scripts.checkpoint.checkpoint_materialize` | 5 | 静态发现 |
| `scripts/data/build_continual_replay.py` | `scripts/data` | `scripts.data.build_continual_replay` | 4 | 静态发现 |
| `scripts/data/build_data_catalog.py` | `scripts/data` | `scripts.data.build_data_catalog` | 31 | 静态发现 |
| `scripts/data/build_rejection_distillation_sft.py` | `scripts/data` | `scripts.data.build_rejection_distillation_sft` | 0 | 静态发现 |
| `scripts/data/build_safety_preferences.py` | `scripts/data` | `scripts.data.build_safety_preferences` | 1 | 静态发现 |
| `scripts/data/build_verifiable_sft_mixture.py` | `scripts/data` | `scripts.data.build_verifiable_sft_mixture` | 0 | 静态发现 |
| `scripts/data/distill_verified.py` | `scripts/data` | `scripts.data.distill_verified` | 14 | 静态发现 |
| `scripts/data/prepare_math_sft.py` | `scripts/data` | `scripts.data.prepare_math_sft` | 0 | 静态发现 |
| `scripts/data/semantic_audit.py` | `scripts/data` | `scripts.data.semantic_audit` | 6 | 静态发现 |
| `scripts/diagnostics/estimate_memory.py` | `scripts/diagnostics` | `scripts.diagnostics.estimate_memory` | 39 | 静态发现 |
| `scripts/diagnostics/profile_report.py` | `scripts/diagnostics` | `scripts.diagnostics.profile_report` | 5 | 静态发现 |
| `scripts/diagnostics/runtime_bench.py` | `scripts/diagnostics` | `scripts.diagnostics.runtime_bench` | 0 | 静态发现 |
| `scripts/evaluation/base_eval.py` | `scripts/evaluation` | `scripts.evaluation.base_eval` | 0 | 同一评测模块的脚本入口 |
| `scripts/evaluation/behavior_eval.py` | `scripts/evaluation` | `scripts.evaluation.behavior_eval` | 9 | 静态发现 |
| `scripts/evaluation/calibrate_answers.py` | `scripts/evaluation` | `scripts.evaluation.calibrate_answers` | 6 | 静态发现 |
| `scripts/evaluation/chat_eval.py` | `scripts/evaluation` | `scripts.evaluation.chat_eval` | 0 | 静态发现 |
| `scripts/evaluation/continual_gate.py` | `scripts/evaluation` | `scripts.evaluation.continual_gate` | 2 | 静态发现 |
| `scripts/evaluation/data_poisoning_audit.py` | `scripts/evaluation` | `scripts.evaluation.data_poisoning_audit` | 0 | 静态发现 |
| `scripts/evaluation/dialogue_eval.py` | `scripts/evaluation` | `scripts.evaluation.dialogue_eval` | 9 | 静态发现 |
| `scripts/evaluation/p0_manifest.py` | `scripts/evaluation` | `scripts.evaluation.p0_manifest` | 0 | 静态发现 |
| `scripts/evaluation/pretrain_data_audit.py` | `scripts/evaluation` | `scripts.evaluation.pretrain_data_audit` | 0 | 静态发现 |
| `scripts/evaluation/process_supervision_audit.py` | `scripts/evaluation` | `scripts.evaluation.process_supervision_audit` | 0 | 静态发现 |
| `scripts/evaluation/runtime_bench.py` | `scripts/evaluation` | `scripts.evaluation.runtime_bench` | 0 | 静态发现 |
| `scripts/evaluation/score_answers.py` | `scripts/evaluation` | `scripts.evaluation.score_answers` | 8 | 静态发现 |
| `scripts/evaluation/sft_audit.py` | `scripts/evaluation` | `scripts.evaluation.sft_audit` | 0 | 静态发现 |
| `scripts/evaluation/sft_compare.py` | `scripts/evaluation` | `scripts.evaluation.sft_compare` | 9 | 静态发现 |
| `scripts/evaluation/sft_human_review.py` | `scripts/evaluation` | `scripts.evaluation.sft_human_review` | 7 | 静态发现 |
| `scripts/evaluation/tok_eval.py` | `scripts/evaluation` | `scripts.evaluation.tok_eval` | 0 | 静态发现 |
| `scripts/evaluation/tok_eval_gate.py` | `scripts/evaluation` | `scripts.evaluation.tok_eval_gate` | 0 | 静态发现 |
| `scripts/mid/mid_train.py` | `scripts/mid` | `scripts.mid.mid_train` | 53 | 静态发现 |
| `scripts/preference/chat_dpo.py` | `scripts/preference` | `scripts.preference.chat_dpo` | 50 | 静态发现 |
| `scripts/preference/chat_rm.py` | `scripts/preference` | `scripts.preference.chat_rm` | 29 | 静态发现 |
| `scripts/preference/precompute_dpo_reference.py` | `scripts/preference` | `scripts.preference.precompute_dpo_reference` | 16 | 静态发现 |
| `scripts/prm/chat_prm.py` | `scripts/prm` | `scripts.prm.chat_prm` | 27 | 静态发现 |
| `scripts/prm/freeze_rollouts.py` | `scripts/prm` | `scripts.prm.freeze_rollouts` | 10 | 静态发现 |
| `scripts/prm/rollout_audit.py` | `scripts/prm` | `scripts.prm.rollout_audit` | 10 | 静态发现 |
| `scripts/rl/chat_rl.py` | `scripts/rl` | `scripts.rl.chat_rl` | 82 | 合成夹具训练和重放 |
| `scripts/self_improvement/experiments.py` | `scripts/self_improvement` | `scripts.self_improvement.experiments` | 8 | 静态发现 |
| `scripts/sft/chat_sft.py` | `scripts/sft` | `scripts.sft.chat_sft` | 65 | 合成夹具流水线 |
| `scripts/tokenizer/bench_bpe.py` | `scripts/tokenizer` | `scripts.tokenizer.bench_bpe` | 1 | 静态发现 |
| `scripts/tokenizer/bench_regex.py` | `scripts/tokenizer` | `scripts.tokenizer.bench_regex` | 2 | 静态发现 |
| `scripts/tokenizer/bench_tokenizer_encode.py` | `scripts/tokenizer` | `scripts.tokenizer.bench_tokenizer_encode` | 0 | 静态发现 |
| `scripts/tokenizer/reuse_tokenizer.py` | `scripts/tokenizer` | `scripts.tokenizer.reuse_tokenizer` | 3 | 静态发现 |
| `scripts/tokenizer/tok_train.py` | `scripts/tokenizer` | `scripts.tokenizer.tok_train` | 15 | LCCC-base RustBPE CLI 实际训练并发布 |
| `tasks/base/base_eval.py` | `tasks/base` | `tasks.base.base_eval` | 16 | BPB 和采样 CLI |
| `tasks/base/pretrain_data_audit.py` | `tasks/base` | `tasks.base.pretrain_data_audit` | 21 | 真实样本数据准入 |
| `tasks/chat_eval.py` | `tasks` | `tasks.chat_eval` | 25 | 静态发现 |
| `tasks/data_poisoning_audit.py` | `tasks` | `tasks.data_poisoning_audit` | 11 | 静态发现 |
| `tasks/p0_manifest_cli.py` | `tasks` | `tasks.p0_manifest_cli` | 8 | 静态发现 |
| `tasks/prm/process_supervision_audit.py` | `tasks/prm` | `tasks.prm.process_supervision_audit` | 4 | 静态发现 |
| `tasks/rl/verifier_acceptance.py` | `tasks/rl` | `tasks.rl.verifier_acceptance` | 2 | 静态发现 |
| `tasks/runtime_bench.py` | `tasks` | `tasks.runtime_bench` | 25 | 静态发现 |
| `tasks/sft/sft_audit.py` | `tasks/sft` | `tasks.sft.sft_audit` | 10 | 静态发现 |
| `tasks/tokenizer/chinese_token_quality.py` | `tasks/tokenizer` | `tasks.tokenizer.chinese_token_quality` | 4 | 静态发现 |
| `tasks/tokenizer/tok_eval.py` | `tasks/tokenizer` | `tasks.tokenizer.tok_eval` | 7 | 静态发现 |
| `tasks/tokenizer/tok_eval_gate.py` | `tasks/tokenizer` | `tasks.tokenizer.tok_eval_gate` | 24 | 静态发现 |
