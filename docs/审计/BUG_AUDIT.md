# 缺陷、复现与修复顺序

## 第一轮只读基线

本地清单 ec916d2c3da385ffff6c8a319cc79e8c2c6438ac1b430af66b63c97fa237e332，1,011 项，WSL Linux。范围覆盖 runs → launch_text → training_cycle → 训练器 → checkpoint_manager → eval，旁路覆盖直接 CLI、优化器、推理和并行分支。已有记录 TEST_REPORT、REGRESSION_RESULTS、LLM 系列只作为复查线索。按请求以本地内容校验版本。训练与测试隔离，原始数据和模型只读。

|优先级|位置和可复现条件|影响、处理与验收计划|
|---|---|---|
|P0|nanochat/optim.py 的 AdamW，FP16 状态 grad=2000，或 β₂ 在 FP32 舍入为 1|错误更新可能静默成功。矩状态与标量预检、极值 FP64 对照，拒绝前不得推进状态。检查分布式路径与正常舍入。|
|P1|scripts/base_train.py 的恢复与重试原先只处理 torch 全局 RNG|非 Torch 随机源漂移。检查 Python、NumPy、CPU、CUDA 与旧格式，4 步与跨进程 2+2 逐步比较。|
|P1|scripts/launch_text.py check_inputs 和 eval/strict.py check_split，原始 BASE 训练有 10 行命中验证，外部清单可遗漏来源|会污染验证。按真实 loader 枚举、独立生成验证视图并绑定清单，注入空集、错配、漏列。风险为 I/O 成本和旧计划不兼容。|
|P1|scripts/training_cycle.py run_cycle 原 189–190 行，严格模式完成后直接读取 best.json|过期或被替换的结果可能复用。要求计划、候选与磁盘检查点一致，异常停止，禁止重开封存集。|
|P1|scripts/training_cli.py phase_multiplier 和 BASE 组 LR，2 步采样 [0,1,0] 三点峰值可完全错开|整个训练可能零有效学习率。拦截空调度，保留单组冻结、合法零端点和旧状态。|
|P2|nanochat/flash_attention.py 预检传入空字典|内核成功后报告构造失败。修复报告路径并测试，不改变内核选择。|

优先防止坏权重与假通过，再验证恢复、训练分支、真实参数更新、数值和资源。新问题和最终验收见下文。

## 第二轮修复记录

本报告绑定 [总审计中的本地内容清单](FULL_REPOSITORY_AUDIT.md)。 行号以修复后清单为准，测试文件位于 tests。P0 会形成无效权重或不可察觉的错误结果，P1 影响续训、资格、评测或特定训练路径，P2 影响诊断与边界。每一行最后一栏同时是持续验收标准。

|等级与状态|位置与原因|复现与处理|回归和标准|
|---|---|---|---|
|P0 已修复|nanochat/optim.py:29、234、372，adamw_step_fused、_coefficient_error、_validate_step_inputs|FP16 状态梯度 2000、β₂=.999999999、零 ε、FP32 平方边界。拒绝无安全矩的 FP16、无效系数与危险平方|test_optimizer_numeric_audit.py 的 half_second_moment、invalid_fp32、adam_square，异常不推进，正常四步对照|
|P1 已修复|nanochat/optim.py:329–440、load_state_dict，重复参数、非法动量或晚组错误|同参数重复登记，后组放非法 momentum。按实际精度和组验证后才写入|同文件 group_coverage、bad_muon_momentum，前组保持原样|
|P1 已修复|nanochat/gpt.py:58 _supervised_cross_entropy、eval/loss_eval.py 约 275、eval/core_eval.py 约 161|16384×128 FP16 零 logits，标签 0，CE 溢出而梯度有限。提升到 FP32 算 CE，保留 FP64 和生成输出|test_raw_logits_precision.py，平均 4.852030277、有限反向|
|P1 已修复|scripts/base_train.py:1321 gather_checkpoint_rng、nanochat/base_rng.py:13–61|在步骤 2 后重启，Python、NumPy 序列重置。新增逐 rank 状态、完整性与重试恢复|test_base_four_step_resume.py，四步逐项一致；旧格式限制见专项报告|
|P1 已修复|nanochat/checkpoint_manager.py:289 save_checkpoint、917 _check_state_rank_alignment|负数/布尔步、列表状态、rank 预检不一致、坏 RNG 和改变 target_weighting。写前全 rank 协调、加载时逐项验证|test_checkpoint_faults.py:238–349，错误不得发布或取代最近有效提交，显式冲突拒绝|
|P1 已修复|scripts/training_cli.py:45 validate_base_lr、base_train.py:972、chat_sft_core.py:174|2 步的 0→1→0 三点或全部峰值为 0。只在离散更新网格上验算可用 LR|test_text_integrity.py:84，无可用更新时退出，合法冻结和零端点仍可用|
|P1 已修复|nanochat/training_routes/decay.py:4 base_optimizer_lineage、scripts/indexer_train.py:229、stage_train.py:574、chat_sft.py:306、481–517|BASE B64 经 CPT 后原 SFT 用另一套默认组。现仅传原始峰值、源与必要选项，禁止把旧动量当新优化器状态|test_text_integrity.py:117 和 test_text_curriculum_smoke.py，每组精确继承配置倍率，显式覆盖仍由 CLI 管理|
|P2 已修复|scripts/chat_sft.py:1781、chat_sft_core.py:226 advance_early_stopping|耐心 1、min_delta 1000、正常终评被记作提前停止。区分有限 epoch 和固定步终点|test_sft_early_stopping.py:94，正常完成与真早停必须分别标记|
|P1 已修复单卡入口|scripts/launch_text.py:121 check_inputs、scripts/text_inventory.py:45–140、eval/strict.py:116 check_split|原件存在交叠，手工清单可漏列。新入口依据真实读入列生成独立视图并核验来源、排除集和计划|test_text_integrity.py:30–64，NFKC、多轮、空验证、缺失或篡改清单均检查。旧自建包仍需来源证明|
|P1 已修复|scripts/training_cycle.py:166 run_cycle、193–209、460–472|保留 training_candidates 后替换 best 或实际权重。重读获准列表、策略、最后晋级、每个 checkpoint ID 和清单|test_text_integrity.py:65，替换后拒绝，正常重启不重复训练|
|P1 已修复|nanochat/training_routes/fairness.py:6 checked_weight_total、FairSampler.index，scripts/stage_train.py:78、524|权重 1 和 1e−25 使正来源不可选。拒绝无分辨率权重、溢出及越界 rank|test_text_integrity.py:101、test_training_fairness.py，失败不推进计数|
|P1 已修复内置与新包|scripts/qwen4_teacher.py:89 check_pack、141 produce|更改原始提示，原检查只复核产出文件。现绑定源问题、答案与拒绝列表|test_qwen4_teacher.py，改源后拒绝。既有无源外部包不补造来源|
|P2 已修复|nanochat/flash_attention.py:212 preflight_attention_backend|空报告字典令成功预检报错。初始化检查列表|test_attention_fallback.py:69，成功写入记录且不扰动 RNG|
|P2 已修复|eval/chat_eval.py:121 run_generative_eval、eval/gsm8k.py:127 run_gsm8k_eval|请求 2 条而生成器只给 1 条或多给，错误分母。逐批核对数量|test_chat_eval_report.py:90，多返和少返均不能出分|
|条件性 P1 已修复|eval/base_eval.py:507 main，固定名 CSV 原地写穿链接|临时目录用软/硬链接指向模拟权重。改为同目录原子替换|test_chat_eval_report.py:116，目标字节不变。同名并发报告仍最后发布者生效|

## 保留的限制

- P1 数值风险。nanochat/optim.py:701–747 与历史低精度词表。小幅梯度写回 BF16 时可有状态推进但参数不变，test_optimizer_numeric_audit.py:232 可复现。三套主入口选 C，不能据此批准所有旧配置。按参数类别比较 FP32 主权重、实际变化和零更新比例后再迁移。
- P1 正式资格。scripts/training_cycle.py::promote 约 297–358，20 步真实 BASE 的两个准确率低于 runs/formal_cycle.json 阈值。维持拒绝。扩充数据和训练后须在同一冻结套件通过，并验证新外测集。此项属于能力不足，不能以修代码宣布消除。
- P1 运行条件。scripts/launch_text.py:22 choose_device 能拦截卡型不符或进程数冲突，无法证明峰值和稳定性。A100、A800、4090、5090、NCCL 各自应执行 [验收路线](../规划/IMPLEMENTATION_ROADMAP.md) 指定场景。实际断电、极端并发和未安装后端没有通过声明。

多步对照、具体注入方法与未测边界见 [模型](MODEL_MATH_AUDIT.md)、[优化器](OPTIMIZER_AUDIT.md)、[精度](PRECISION_AUDIT.md)、[恢复](CHECKPOINT_RESUME_AUDIT.md)、[后端](ATTENTION_INFERENCE_AUDIT.md)和[逐项风险表](HISTORICAL_BUG_REGRESSION.md)。

## 推理补充计划

完成主回归的 08f4f15e 快照中，nanochat/engine.py:162、362 只支持 top_k，scripts/chat_cli.py:118 外部路径固定 top_p=1。P2 功能缺口。范围限原生 Engine 和交互 CLI。新增显式可选参数，保持 v1 配置、旧 RNG 轨迹和固定评测的缺省调用，禁止对全策略训练日志使用截断分布。验收包括并列、累积边界、掩码、非法值、混合 top_k、CPU/CUDA、CLI 下传、旧种子和标准引擎回归。

补充验收已完成。新的引擎、对话 CLI 及 test_nucleus_sampling.py 均纳入交付指纹，受影响测试 222 项通过。新参数不改变缺省采样分布。排序成本和未接入路径见 [推理专项第 8 节](ATTENTION_INFERENCE_AUDIT.md)。
