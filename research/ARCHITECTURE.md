# 本地训练地图与启动

基线见 [改动前记录](MASTER_PLAN.md)。路径相对工作区根。实测分为离线输入验证、微型训练、独立开发集评测。没有把单元测试、模型能生成文字或代码路径存在记为发布能力。

## 单卡入口

在 WSL Linux 进入 `/mnt/d/Python/nanochat`，把 `NANOCHAT_TRAIN_PYTHON` 指向已备齐本地依赖的 Linux Python。仓库常规环境锁定 torch 2.9.1，3090 目标通过独立环境验证 2.5.1+cu124 的 API。不要在 2.5.1 环境直接运行会切回根锁文件的同步。PyTorch 的 [历史版本安装说明](https://pytorch.org/get-started/previous-versions/) 包含 2.5.1 的 CUDA 12.4 包。入口取 CUDA_VISIBLE_DEVICES 的第一张可见卡，显式隐藏时保留隐藏，不调用 torchrun。

|Shell|BASE 配置|实际验证范围|
|---|---|---|
|[4060_full](../runs/4060_full.sh)|4060、4060 Ti、4090、5090 共用 RTX 路径。d2、GQA、2048、20 步|4060 Ti 实测，其他型号只检计划|
|[3090](../runs/3090.sh)|专用 d6、宽 768、12 Q 头、GQA-2、2048、单步 2048 输入槽，86,900,774 参数|计划、离线检查、错卡拒绝、同尺寸 4060 Ti 上两套 PyTorch 实训。3090 真卡待验|
|[ampere.sh a100](../runs/ampere.sh) 与 [ampere.sh a800](../runs/ampere.sh)|分别单卡。正式 d32 Dense、DSA、含 indexer，BASE 总批 262144，2048 上累积 128，第 1 步起同一门禁|离线检查和参数估算。显存、时长和收敛未验|

```bash
export NANOCHAT_TRAIN_PYTHON="$(command -v python)"
bash runs/3090.sh --plan
bash runs/3090.sh --check
bash runs/3090.sh --stage-data --exact-view
bash runs/3090.sh --run --exact-view --run-dir outputs/experiment-3090-v2
```

最后一条只在目标卡上启动。切换卡型请换对应 Shell 和新运行目录。默认仅检查，`--plan` 展示计划，`--check` 读模式和 JSONL，`--stage-data` 才做全量隔离。实验档可设 `--base-steps`、`--mid-steps`、`--sft-steps`。保留 `--prepare BASE DIALOGUE KDCONV` 配套本地原料。命令行可用 `--help` 核实参数。原始数据和历史权重不得当新输出目录。新留出题绑定可能使旧计划的身份校验拒绝续训，保持原计划与对应代码及缓存，新实验使用新目录。

## 从命令到训练与发布

|子系统|调用与文件|状态及约束|
|---|---|---|
|配置、CLI、硬件|[launch_text](../scripts/launch_text.py) choose_device → build_plan → [formal_plan](../scripts/formal_plan.py) compile_recipe → [training_cli](../scripts/training_cli.py) base_parser / sft_parser → [training_config](../nanochat/training_config.py) head_layout、accumulation_plan|计划解析、meta 估算、错卡与多进程拒绝。仅 3090 新增 BF16 解析梯度前检|
|采集、处理、清洗|[prepare_formal_data](../scripts/prepare_formal_data.py) prepare → stage_parquet / dialogues → [LCCC](../tasks/lccc.py) classify_lccc_turns|本地文件导入。多轮尾部无回答则不监督。未新增自动联网采集|
|隔离、版本、去重|check_inputs → [pipeline_audit](../nanochat/training_routes/pipeline_audit.py) audit_stage_splits → [text_inventory](../scripts/text_inventory.py) prepare_view 或 [prepare_exact_view](../scripts/prepare_exact_view.py) → bind_view|默认校验来源和留出，额外开关按完整训练样本去重。仅精确文本与问题级 NFKC 标识，不覆盖改写、PII、子串或语义泄漏|
|配比与数据加载|[tok_train](../scripts/tok_train.py) quota_budgets、[sampling](../nanochat/training_routes/sampling.py) prepare_datasets、[dataset](../nanochat/dataset.py) get_parquet_paths → [dataloader](../nanochat/dataloader.py) tokenizing_distributed_data_loader_with_state_bos_bestfit → [prefetch](../nanochat/prefetch.py)|文件签名、分 rank 取数、缓冲、拼接、文档掩码与恢复。跨节点实际顺序未验|
|分词器与编码|tok_train.text_iterator → [RustBPETokenizer](../nanochat/tokenizer.py) → get_tokenizer → [encoding](../nanochat/training_routes/encoding.py) encode_row|本地快照与词表检查。保留 Regex 13K 研究配置和入口 32768|
|模型、嵌入、残差与归一化|[model_config](../nanochat/model_config.py) GPTConfig → [gpt](../nanochat/gpt.py) GPT.init_weights / forward → Block、norm、MLP；[residual](../nanochat/residual.py) DepthMixer、StreamGate|主线 Dense，输入与输出表分开。原生 RMSNorm 与可选残差扩展按配置分流，FFN 的 ReLU² 和 SwiGLU 不互换权重|
|注意力与位置|[attention_common](../nanochat/attention_common.py) apply_rotary_emb → [flash_attention](../nanochat/flash_attention.py) resolve_attention_backend、packed_document_attention_masks；[rotary](../nanochat/training_routes/rotary.py) scale_frequencies|普通 d6 用原生 RoPE，基数 100000，整头旋转。Partial 来自特定 QSA 配置。高基数 Qwen4 路径与普通 GQA 分开。线性与 NTK 需显式配置|
|损失、反传、累积与裁剪|[base_train](../scripts/base_train.py) → GPT.forward、[supervised_loss](../nanochat/supervised_loss.py) → backward → [optim](../nanochat/optim.py) MuonAdamW.step|忽略无监督位置，SFT 按窗口统计，有限性和全局范数先于更新。按 mask 检验，不能只看平均 loss|
|优化器与调度|GPT.setup_optimizer → base_batch_lr_scale、get_lr_multiplier → Muon 与 AdamW 更新，细节见 [原审计](../docs/审计/OPTIMIZER_AUDIT.md) 和 [本次基准](../实验报告/研究对照/BENCHMARK_RESULTS.md)|词表等与矩阵独立分组。修复 CUDA eager 标量重载，不改变 beta、衰减、动量与正交化公式|
|混合精度|[precision](../nanochat/gpu_profiles/precision.py)、[training_stats](../nanochat/training_stats.py) CompileTimer、[fp8](../nanochat/fp8.py)、[mx_quant](../nanochat/mx_quant.py)|d6 使用 BF16 计算与 C 档。前反向激活、参数、梯度、矩、归约和序列化需分别核对。未降级所有 FP32 状态|
|日志、快照、恢复|[run_identity](../nanochat/run_identity.py) RunRecorder.log → [checkpoint_manager](../nanochat/checkpoint_manager.py) save_checkpoint、load_checkpoint、build_model|模型、优化器、随机状态、数据游标、训练计划、分词器及文件清单。目录提交后再可见，恢复拒绝身份错配|
|BASE、MID、SFT|[training_cycle](../scripts/training_cycle.py) run_cycle → train_direct → base_train / [chat_sft](../scripts/chat_sft.py)；[mid_train](../scripts/mid_train.py) compile_plan → [stage_pipeline](../scripts/stage_pipeline.py) run_pipeline|[正式计划](../runs/formal_cycle.json) 及 [七段 MID](../runs/mid_training.json) 经开发门禁。失败即停止。小型链验证不构成正式训练完成|
|教师与蒸馏|[qwen4_teacher](../scripts/qwen4_teacher.py) read_manifest / check_pack → [stage_train](../scripts/stage_train.py) train_stage → [distillation](../nanochat/training_routes/distillation.py) kd_loss|默认 Qwen4 文本包 20 训 6 验，序列监督与在线 logits 蒸馏分开。可用 --no-teacher、--qwen4-teacher 或 --distill 替换|
|偏好、DPO、RL|[preference](../nanochat/training_routes/preference.py) preference_loss、[stage_objectives](../nanochat/stage_objectives.py) dpo_loss、[advantages](../nanochat/training_routes/advantages.py)、[joint](../nanochat/training_routes/joint.py)|提供 --dpo TRAIN VALIDATION STEPS 才插入真实偏好对。联合阶段含可验证奖励。不宣称完成人类反馈采集、安全对齐、通用 RLHF 或真实线上奖励校准|
|推理、缓存与批处理|[engine](../nanochat/engine.py) Engine → KVCache、sample_next_token；[continuous_batch](../nanochat/continuous_batch.py) submit / tick / cancel|1,024 和 1,025 分块的 12K 机制测试，与通过长文本质量门禁分开|
|评估与发布|[loss_eval](../eval/loss_eval.py) evaluate_bpb、[promotion](../eval/promotion.py) evaluate_dev / assess → [strict](../eval/strict.py) select / final|开发评分与封存发布分离，不能把封存题回用于训练。此次没有发布模型|
|测试|[BASE 恢复](../tests/test_base_four_step_resume.py)、[离线链](../tests/test_text_curriculum_smoke.py)、[双版本兼容](../tests/test_torch25_training.py)、[数据](../tests/test_prepare_exact_view.py)、[启动](../tests/test_launch_3090.py)|命令与未覆盖路径见 [回归](../实验报告/研究对照/REGRESSION_RESULTS.md)|

## 当前验收边界

入门试验可走本地数据、分词、随机初始化、BASE、恢复、MID、SFT、KD、DPO、可验证奖励、生成和定量评测。真实正式晋级仍需高质量中文数据、留出偏好与奖励、上线前安全评测、独立封存集、同一候选全阶段达标和实机预算。额外架构、剪枝和量化默认不开。未删除动态入口、配置、旧数据、原权重或未知依赖。
