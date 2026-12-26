# 「需优化」实施核对记录

日期：2026-12-13（Asia/Shanghai）。行号均为原 Excel 主表的实际行号。原始核实结论、每项方案和验收条件见 [逐项核查](../审计/optimization_audit_2026-12-13.md)。该表及本记录是核查材料，不是运行指令。

## 口径

- **代码到位**：当前工作区有可运行入口和对应定向回归；仍须按具体设备、数据和预算验收真实效果。
- **流程到位，实证待验**：协议、报告或试验入口存在，但缺完整目标语料、人工审核、目标设备或正式模型结果。
- **部分到位**：仍有明确实现或集成测试缺口；不能把已有单测当成整项完成。
- 本记录只写可从代码确认的覆盖，不将开发用中文 15 题、单机短程 smoke、合成数据或 4060 Ti 结果冒充正式质量和性能结论。

## 工程、数据和训练

| 行 | 当前覆盖与证据 | 状态 |
| --- | --- | --- |
| 2 | Base/SFT 的 `BudgetGuard` 与 campaign 持久 attempt 账本累计必需训练、Base/SFT 评测的 GPU 秒；失败重试、首次 checkpoint 前异常、进程组超时及恢复均计费，`acceptance.json` 复核总预算；`nanochat/campaign.py`、`scripts/campaign.py`、`runs/4060.sh`。整程目标设备预算实跑待验。 | 流程到位，实证待验 |
| 19 | 转换期来源/组划分、精确交叉检查、近重复候选与 `split-audit` 状态；`data/parquet/quality.py`。完整 LCCC 精确审计发现 3 条跨验证/测试重复，修正版删去全部 1,063 条；`near-duplicates --full-scan` 以有界 val/test 前缀索引和 train 流式扫描生成全量跨 split 候选，上限触发不发布完整报告，审计对账覆盖行数、方法及参数。全量运行、来源组信息及人工审核尚未完成。 | 流程到位，实证待验 |
| 49 | Tokenizer 按来源配额及文内起点抽样，并冻结输入与参数；`scripts/tok_train.py`。 | 代码到位 |
| 50、51 | 分类压缩、数值/中文切片及线程/批量基准入口；`scripts/tok_benchmark.py`。尚无目标语料的配对基准结果。 | 流程到位，实证待验 |
| 70 | Base/SFT 按成功更新数或经过时间保存，恢复保留边界；两训练入口。 | 代码到位 |
| 71 | 不可变 checkpoint 的 `latest/best/final` 原子标签、下游引用安全的只读保留预览和多版本容量预算；`nanochat/checkpoint_manager.py`、`scripts/checkpoint_retention.py`。实际删除默认关闭，需依据预览另行执行人工保留决策。 | 代码到位 |
| 80 | `runs/acceptance.sh` 提供显式 CPU 回归、固定短程真实 4060 smoke、预注册封存题集质量验收三层入口；每次保存日志、来源/配置/数据指纹、结果与退出原因，失败向调用方传播。封存模式拒用仓库 15 题开发集，复用 `runs/4060.sh` 和 campaign acceptance；`tests/test_acceptance_script.py` 的 4 项 WSL 脚本自检通过。当前仓库没有 CI 配置，仍需把脚本接入实际 CI/发布门禁，并提供独立封存题集与阈值。 | 部分到位 |
| 81 | `acceptance.json` 区分实验完成、可恢复、可推理与质量状态，验证 Base/SFT checkpoint、评测关联及可选预注册 suite/protocol SHA、最小题量和正确率阈值；`nanochat/campaign.py`。没有封存测试策略时 `quality_passed` 为 null。 | 代码到位，质量待验 |
| 82 | 独立目录 Base→中断→新进程续训→评测→SFT→中断→续训→评测的可选 CLI smoke；`tests/test_campaign_process.py`。 | 流程到位，实证待验 |
| 84 | 设备/dtype 对应峰值资料、未知值 N/A、训练与推理共用口径；`nanochat/hardware_metrics.py`。3090、A800/A100 实测待做。 | 流程到位，实证待验 |
| 111 | Base/SFT 记录启动资源、模型恢复、优化器、数据 ready、首验、首更新及编译时间，按 Rank 最大值汇总；`scripts/base_train.py`、`scripts/chat_sft.py`。SFT 定向回归通过，目标设备冷/暖启动重复测量待做。 | 流程到位，实证待验 |
| 118 | 复制、提取、运算的结构化生成器，按题族划分 train/dev/test 并核对答案；`data/verifiable_tasks.py`。 | 代码到位 |
| 121 | LCCC 裁剪/拒绝决策和原因计数；`tasks/lccc.py`。 | 代码到位 |
| 125、127、128、131、132 | 独立 fresh 目录、run ID、原子 manifest、锁、跨阶段续跑与歧义拒绝；`nanochat/campaign.py`、`scripts/campaign.py`、`runs/4060.sh`。 | 代码到位，实跑待验 |
| 126 | 转换产物与 Tokenizer 的源字节/参数/输出哈希复用，重训写新目录；`data/parquet/convert_to_parquet.py`、`scripts/tok_train.py`。 | 代码到位 |
| 130 | Base/SFT 均有真实新进程连续训练与中断恢复对照；`tests/test_base_signal_resume.py`、`tests/test_sft_trajectory.py`。Base 的 CPU 两步对照逐位比较每步 Loss、模型、优化器（含有效 LR/Muon 动量）、装箱游标与 Torch RNG，并重放首个未消费批次及独立文档目标 Mask；SFT 对照逐位比较 Loss、模型、优化器、装箱游标及 Torch/Python/NumPy RNG。目标 GPU 和多 Rank 长程验收待做。 | 流程到位，目标环境待验 |
| 158、206 | 内容簇曝光统计、限额与冻结有效 Token 配方；`nanochat/mix_calibration.py`、`scripts/chat_sft.py`。目标语料重复簇审核及配方消融待做。 | 流程到位，实证待验 |
| 316 | 优化器在更新前汇总全 Rank 非有限梯度，记录全局范数/更新比例；`nanochat/optim.py`。 | 代码到位 |
| 319 | 运行身份、代码快照、结构化事件与评测回链；`nanochat/run_identity.py`、`scripts/fixed_eval.py`。实际归档需随正式运行生成。 | 流程到位，实证待验 |
| 320 | 离线依赖聚合预检接入训练、推理、评测和 Tokenizer 入口；`nanochat/offline.py` 及各 CLI。 | 代码到位 |
| 321 | checkpoint 损坏/缺片/ENOSPC 与 Base SIGTERM 进程回归，campaign SFT 重启 smoke；`tests/test_checkpoint_faults.py`、`tests/test_base_signal_resume.py`、`tests/test_campaign_process.py`。目标多卡故障矩阵待做。 | 流程到位，实证待验 |
| 401 | 隔离子进程稳态 Device Batch 候选、显存余量和保守回退；`scripts/optimization_experiments.py`。正式设备候选需实测。 | 流程到位，实证待验 |
| 402 | Base/SFT 的可选按 Rank 阶段记录覆盖限额训练更新的数据装箱/H2D、前向、反向、通信/优化器，以及验证和保存；`scripts/optimization_profile.py` 汇总各 Rank 的 p50/p95/最大值和每步最慢 Rank 的阶段包络，标明同步采样会改变重叠、分段不可相加。Base 另保留算子 trace 与 dataloader 读取/分词/装箱/H2D 明细。目标设备多卡关键路径及关闭 profiler 的端到端收益仍待实测。 | 流程到位，实证待验 |

## 模型、推理和数值

| 行 | 当前覆盖与证据 | 状态 |
| --- | --- | --- |
| 4 | Base/SFT 在首次成功更新后采样 live 参数、梯度、优化器状态、未归因分配量，另报 CUDA peak allocated/reserved；`nanochat/hardware_metrics.py`、两训练入口。各项 Rank 最大值不能相加当峰值；4060 Ti/3090 对照实测待做。 | 流程到位，实证待验 |
| 17、18 | 统一有限候选 Top-K 并列规则、极低温度和非有限 Logits 拒绝；`nanochat/engine.py`、`nanochat/gpt.py`。 | 代码到位 |
| 30 | 模型级分块/逐 Token 的 logits、KV、Smear 回归及后端探针；`tests/test_kv_cache_gpt.py`。目标 GPU 全后端矩阵待跑。 | 流程到位，实证待验 |
| 32 | 仅 SFT 可选稀疏 LM Head，有全 mask/梯度/compile 等价回归；`nanochat/gpt.py`、`tests/test_sparse_lm_head.py`。真实 SFT 性能收益待测。 | 流程到位，实证待验 |
| 36、37 | 设备绑定后精度策略、严格 FP32、FP8 实形状前反向预检与恢复冲突检查；`nanochat/common.py`、`nanochat/fp8.py`、训练入口。目标 FP8 设备训练待验。 | 流程到位，实证待验 |
| 40 | `tests/test_precision_matrix.py` 用同一源 checkpoint 验证 CPU FP32 与 4060 Ti 严格 FP32/BF16 的 Loss→梯度→更新→生成→新进程恢复；每种精度连续/恢复的逐步 Loss、模型、优化器、RNG 和生成结果严格一致。WSL CPU/CUDA 各 1 项通过；FP16/FP8 全模型矩阵及目标设备仍待实验。 | 流程到位，实证待验 |
| 60 | 推理模型可选常驻 BF16/FP16 Linear 权重，敏感标量保留精度；`nanochat/gpt.py`。真实 TTFT/TPOT、显存与答案配对待测。 | 流程到位，实证待验 |
| 61 | `scripts/precision_compare.py` 在同 checkpoint/Tokenizer/共同金标准前缀上以严格 FP32 对 BF16、FP16、可用 FP8 算子做全词表数值配对；可选 `--paired-max-new-tokens` 还用同一固定题集、金标准历史、贪心解码逐题配对答案正确率/结束原因、答案 BPB、生成延迟和 CUDA 峰值显存，并显式记录后端差异及不支持组合。真实质量与资源配对仍待执行，FP8 是算子计算量化而非权重存储量化。 | 流程到位，实证待验 |
| 63 | RL 启动拒绝无 GradScaler 支持的 FP16，BF16/FP32 保留；`scripts/chat_rl.py`。 | 代码到位 |
| 317 | 固定位置、长度、干扰的检索/复制上下文探针；`nanochat/context_eval.py`、`scripts/context_eval.py`。实际模型长度结论待测。 | 流程到位，实证待验 |
| 327 | FP8 前向、输入梯度、权重梯度的分位数和阈值报告；`scripts/fp8_numerics.py`。CPU 控制不算 FP8 通过。 | 流程到位，实证待验 |
| 338 | FA2/FA3 加载/探针诊断与 SDPA 回退；`nanochat/flash_attention.py`。 | 代码到位 |
| 372 | Prefill、TTFT、TPOT、常驻权重/KV 读量和估算利用率；`scripts/infer_bench.py`。目标设备基准待做。 | 流程到位，实证待验 |

## 评测、SFT 和 RL

| 行 | 当前覆盖与证据 | 状态 |
| --- | --- | --- |
| 6 | 固定评测逐题记录真实结束、空答/短答/重复及覆盖率；`nanochat/fixed_eval.py`。正式模型退化阈值需预注册。 | 流程到位，实证待验 |
| 21 | 15 题中文开发集及题目/评分协议；`eval/zh_capability_dev_v1.jsonl`、`docs/运行与评测/eval_protocol.md`。没有独立审题和封存测试集。 | 流程到位，实证待验 |
| 22 | BPB/CORE/SFT/Chat/固定评测空集、零目标与非有限值拒绝；`nanochat/loss_eval.py`、`nanochat/core_eval.py`。 | 代码到位 |
| 334 | Base 语言/领域/长度 BPB 按目标位置和字节归属分桶，校验回和；`nanochat/eval_buckets.py`、`scripts/base_eval.py`。 | 代码到位 |
| 433、435 | 固定评测与 ChatCORE 的逐题身份/输出，工具 off/calculator 单独协议；`scripts/fixed_eval.py`、`scripts/chat_eval.py`。 | 代码到位 |
| 438、439、441 | Base/SFT 共用固定题集、gold/self 多轮、逐题配对与 Wilson/题族 bootstrap；`nanochat/fixed_eval.py`。正式结果须基于相同协议和实际 checkpoint。 | 流程到位，实证待验 |
| 440 | 开放题五维盲评规则写在 `docs/运行与评测/eval_protocol.md`；暂无封存题集、双评记录或一致性实证。 | 流程到位，实证待验 |
| 24 | GSM8K 严格最终答案解析与空真值拒绝；`tasks/gsm8k.py`。人工标注的奖励校准集、误判率及投机检验待做。 | 流程到位，实证待验 |
| 26、27 | RL rollout 保留真实结束/Mask/采样来源，默认原策略 `temperature=1, top_k=0`；`scripts/chat_rl_rollout.py`。 | 代码到位 |
| 151 | CLI 复用 `tokenizer.render_next_turn`，与 SFT/固定评测共享渲染器；多轮、系统消息和工具 Token 历史的逐 Token 回归见 `tests/test_tokenizer.py`。 | 代码到位 |
| 152 | SFT 可验证任务最终答案 span 对齐，独立统计普通文本、可验证任务整体及答案 CE；`scripts/chat_sft.py`、`nanochat/loss_eval.py`。 | 代码到位 |
| 155、156 | 有效样本/目标/任务门槛和可恢复 early stop/best 状态；`scripts/chat_sft_core.py`、`scripts/chat_sft.py`。正式门槛须在目标数据上预注册。 | 流程到位，实证待验 |
| 328、329、330 | RL 技术失败过滤、全零/满分组与有效更新诊断、固定前缀策略 KL 探针；`scripts/chat_rl.py`、`scripts/chat_rl_state.py`。长程 RL 质量与多卡实跑待做。 | 流程到位，实证待验 |

## 合并需求闭环

原表的 12 个合并行仍保留实际需求，不计作独立开发项：436→6、430→19、425→21、424→22、113→84、339→36/通用恢复、342→71、343→319、398→130、422→334、437→152、443→61。上表各主项状态同样适用于并入行。第 443 行要求的同前缀全词表 KL、Top-k/Top-1 和小分差诊断已由 `scripts/precision_compare.py` 覆盖，WSL CPU 自配对与 CUDA BF16 配对定向测试 5 个通过；它不能替代第 61 行尚待进行的真实生成质量和资源消耗配对。其中 430/19、425/21、113/84、398/130 仍有待验或待补部分。

## 本机 LCCC 全量数据核验

- 原始来源共 6,850,506 条。转换审计发现规范化精确重复 1,063 条，其中验证集与测试集之间 3 条；原版 `split-audit` 为 `fail`。逐条哈希记录和报告保存在忽略目录 `dev-ignore/4060-data-20261213/original-audit/`。
- 用 `dev-ignore/4060-data-20261213/lccc-dedup.yaml` 生成新版本，按验证集、测试集、训练集的优先序保留一份，实际删去 1,063 条。新版本 train 6,819,450、val 19,996、test 9,997 条，全部 Parquet 分片大小及 SHA256 校验通过，剩余精确跨 split 重复为 0。
- 新版本的 `split-audit` 为 `needs_review`：来源无完整 `group_id`，全量近重复候选扫描尚未运行，亦无人工复核。此结论仅可用于开发性短程运行，不能作为封存质量门禁的污染豁免。扫描入口为 `data.cli near-duplicates --full-scan`；索引文档数、前缀 postings、完整 shingles 与候选比较均有显式上限，超限停止且不发布完整报告；候选清单截断也不能通过审计。正式审计只接受字符 5-gram Jaccard 阈值不高于 0.85，避免阈值 1.0 退化为精确重复检查。若同版本已有 pilot 报告或崩溃留下候选文件，先人工确认并归档，再重跑；命令不会自动覆盖。

## 正式验收所需外部输入

1. 完整 Base/SFT/RL/量化校准数据来源清单、全量跨 split 近重复候选扫描及人工复核；既有小样本 pilot 不能证明全量无污染。
2. 独立审题并封存的中文最终测试集、预定质量/退化阈值，以及开放题双人盲评与争议复核。
3. 目标 3090、A800/A100、多卡和 FP8 配置的真实训练/推理配对记录。4060 Ti 或 CPU smoke 不能推断其他设备的吞吐、显存、数值和质量。

在这些输入存在之前，`acceptance.json` 的 `quality_passed` 保持 null 是正确状态，任何报告不应把“实验完成、可加载”写成“模型质量达标”。
