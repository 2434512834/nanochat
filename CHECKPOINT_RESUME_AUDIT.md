# 检查点与精确恢复

## 修改前计划与风险

对应 [总审计](FULL_REPOSITORY_AUDIT.md) 的本地初始快照，1011 个文件，SHA-256 `ec916d2c3da385ffff6c8a319cc79e8c2c6438ac1b430af66b63c97fa237e332`。按要求只核对本地文件。补充记录文件摘要前缀，`scripts/base_train.py EDA942D135D21EBB`、`nanochat/checkpoint_manager.py E69E59B0176D520E`、`tests/test_checkpoint_faults.py F153F194A6CD6A2F`、`tests/test_base_signal_resume.py A797C43B47FE365C`。

已阅读项目规范、历史审计与本地恢复实现。优先核对永久风险清单 4.3 中精确恢复、AMP 与采样状态，关联异步预取、分布式保存、异常退出、调度、质量复评。影响路径为 BASE 启动与恢复 → 数据加载与预取 → 跨微批监督归一化 → 参数更新 → 保存各 rank 状态 → 校验候选与恢复 → 终步评测补发。共用读取器同时服务 SFT、RL 和阶段训练。

| 优先级 | 修改前证据与影响 | 复验计划 |
|---|---|---|
| P1 | `scripts/base_train.py:1314–1324,1385–1400,1736–1772` 只收集和恢复 Torch CPU 与本 rank CUDA。Python、NumPy 全局序列无法跨进程续接。数据加载器有单独的打乱状态，不能代替全局状态。 | 同一四步计划独立进程跑连续与 2+2。逐步捕获模型实际输入、目标、文档边界、损失、各组 LR 和三个 CPU 生成器输出，逐项核对权重、优化器、采样状态和有效 token。 |
| P1 | `nanochat/checkpoint_manager.py:879–938,967–982,1155–1177` 选择候选和终步补验使用不同的状态检查。损坏的 RNG 可能晚至恢复才报错。多 rank 必须同时拒绝非法状态。 | 注入损坏字节、错 rank、缺失状态，确认显示错误而且最后有效版本仍可选。历史仅有 Torch 状态的记录要明确恢复边界。 |
| P0 待验证 | `save_checkpoint` 在暂存区写文件，最后替换元数据。强制进程退出可能留下不完整的目标文件。 | 在实际文件替换阶段中断进程，再次尝试保存。检查不可见半成品、旧步哈希、显式加载失败和重试。另跑磁盘空间耗尽、并发、损坏分片、Gloo 各 rank 失败传播。 |

验收限定 WSL Linux、CPU 单线程、临时数据与检查点目录。任何 CUDA、NCCL、低精度或异步内核结论须有对应运行证据。修改期间不碰历史权重和用户数据。

补充风险 P1，发现 `save_checkpoint` 原生入口对负步数、布尔步数及列表形式的优化器均能发布。后两种可能占用原合法步号或在自动选择后读失败。另有 rank、分词器可信标志检查早于首个集体通信，错误 rank 可使同伴等待。计划将这些检查并入共同预检，在写分片前统一拒绝；补两进程 Gloo 注入与单进程无新提交检查。

## 修复后的验收结论

**BASE 单进程、CPU、FP32、SDPA 的四步对照达到位级一致。** 此处指逐步比较的数值与状态，不包括整个目录、整份元数据文件或日志字节。未测 CUDA/NCCL 位级一致性。该结论也不延伸到全部多任务训练阶段。

| 更新 | A 与 B 的 nats / 有效目标 | 有效目标 | LR 倍率 | 第 1 组 LR | 第 2 组 LR | 输入、权重、优化器、RNG |
|---|---:|---:|---:|---:|---:|---|
| 1 | 5.585570942271840 | 11 | 0.5 | 7.654655446197434e-05 | 2.870495792324037e-03 | 全等 |
| 2 | 5.580971336364746 | 10 | 1 | 1.530931089239487e-04 | 5.740991584648074e-03 | 全等 |
| 3 | 5.571687524968928 | 11 | 0.525 | 8.037388218507305e-05 | 3.014020581940239e-03 | 全等 |
| 4 | 5.565321922302246 | 10 | 0.05 | 7.654655446197434e-06 | 2.870495792324037e-04 | 全等 |

### 可重放方法

`tests/test_base_four_step_resume.py:66–135` 调用 `tests/test_base_signal_resume.py` 的临时词表、Parquet 与独立解释器助手。A 正常执行 4 步，B 也从一开始指定 4 步，在第 2 次更新日志后向本进程发送 SIGTERM，验证可恢复边界与 signal_stopped 状态，再以新的进程和 `--resume-from-step=2` 完成。两条路径始终使用同一数据目录和相同四步调度。小模型使用随机初始化，1 层、宽度 64、MHA、T=8、每设备批次 1、每步 16 个输入 token，梯度累积 2 次，梯度范数上限 0.1，模型种子 123、数据打乱种子 321、注意力 dropout 0.2、预热 2 步、衰减比例 0.5、权重衰减 0。每步保存，每两步验证，验证预算 16 token。该测试关闭 Dynamo 编译和版本库信息采集。

1. 第 24–44 行在 `GPT.forward` 内记录每个参与反传的微批输入、目标及文档 ID，在成功更新事件内采集损失和、目标总数、8 组 LR、倍率及随机数。四步共 8 个微批，输入 64 token、有效监督 42 token，掩掉 9 个边界目标，6 个输入填充，打包 17 个文档。记录写入仅允许新建的逐步文件，重复更新同一步会失败。
2. 每步用 `load_checkpoint_with_tokenizer(load_optimizer=True)` 重新校验并载入两边文件。比较全部 13 项权重状态、9 项优化器 state 及完整参数组。整数和结构逐项检查，张量按原 dtype、shape、连续视图的原始字节比较，Python 浮点用 IEEE 754 双精度字节比较。表中 LR 只展示前两组，代码比较全部组。终评两者均为 **8.03275403184818 BPB**，且两份终评均已完成。数值对照没有设置容差。
3. 配置、精度、优化器初始 LR 与 LR 策略、调度记录、AMP 状态、完整数据游标及打乱状态、分词器和验证指纹、累计数据统计、每来源与领域监督数、平滑损失、溢出次数、各生成器状态均逐步核对。训练策略的注意力预检中只排除每次启动独有的报告文件名和时间戳。运行 ID、计时、发布 ID、日志路径及被中断时的状态标记本来就不同。
4. 测试入口每次成功更新额外抽取一次 Python、NumPy、Torch CPU 随机数，防止未消费的生成器造成假通过。该观测会推进 RNG，两个分支完全对称。普通 CPU BASE 的主要随机路径仍由模型和独立数据打乱器驱动。此处没有对梯度本身另作四步逐元素相等断言。

### 故障与修改依据

| 编号 | 基线证据、修复位置与原因 | 回归和边界 |
|---|---|---|
| CP1 · P1 | 基线以 Python、NumPy 分别设初始种子 17、19。第 3 步连续组取值为 0.2896253777644655、0.24693797316632704，恢复组却回到 0.8066907771186791、0.09753360174945158。Torch 两组同为 0.891190230846405，原先这条 CPU 路径的权重也相同。故障在进程全局 RNG 状态丢失。现由 `scripts/base_train.py:1321–1328,1389–1405,1659–1660,1742–1745,1776–1780` 在训练循环前按模型种子加 rank 初始化，按 rank 保存、恢复及重试回退。 | `nanochat/base_rng.py:13–73` 复用 `scripts/chat_sft_core.py:26–109` 的可验证 JSON 数据结构，保留原 cpu、cuda 字段，增加 Python、NumPy、rank、摘要。新版 loop_state 的 rng_version=2，与检查点文件版本独立。新测试第 3 步两组均得到 0.4072417636703983、0.2268514535642031、0.891190230846405。历史 Torch 双字段格式可继续载入，恢复时明确提示无法精确重建 Python/NumPy；没有捕获用户自建的独立生成器。 |
| CP2 · P1 | 基线候选检查只对齐数据和优化器 rank，坏 RNG 可延后报错。`checkpoint_manager.py:917–937,1181–1192` 在保存、候选筛选、显式加载优化器、补发终评时检查。新记录含逐 rank 摘要，可识别单个合法字节被改动。 | `test_checkpoint_faults.py:282–307` 改 CPU 字节、NumPy 键、Python 字段、rank 或整列状态，均要求拒绝显式续训；自动续训选上一步，仅读模型仍允许该步。摘要用于意外损坏检测，元数据与摘要一起被重写时无法提供来源认证。 |
| CP3 · P1 | 直接传 `step=True` 会生成 `meta_000001.json` 占用有效步，负数生成 `meta_-00001.json` 无法枚举。传列表优化器曾被 `find_last_step(purpose="resume")` 选中，但加载报告 shard 不匹配。新 `save_checkpoint` 第 289–345 行拒绝非法步号及非字典模型、优化器。 | `test_checkpoint_faults.py:235–246` 检查错误后无提交及权重，随即能安全发布合法步。检查对象结构不等于检查所有模型数值，优化器内部状态还需由对应实现验证。 |
| CP4 · P1 | 基线先根据传入 rank 和 tokenizer_verified 在本进程抛错，正常同伴可能停在首次广播。现用通信组真实 rank 控制广播，预估写入大小时统一汇报本地 rank、分词器标志、步数和分片结构冲突。 | `test_checkpoint_faults.py:310–342` 在同一个二进程 Gloo 组中分别注入错误 rank、不同步号、未验证分词器和错误优化器，再使 rank 1 硬退出。只覆盖全员一致调用分片保存。仅 rank 0 调用的模型导出与全员保存优化器的调用约定仍须一致。 |

### 其他阶段与提交路径

- BASE 由 `base_train.py:310–418,953–970,1150–1175,1565–1675,1751–1758` 读取并冻结步数、全局批量、调度配置和优化器参数组。这里没有独立的有状态 scheduler 对象，LR、Muon 动量和衰减从已提交步、总计划、初始值和策略重算。进程中止后的预取批次按首个未消费游标重放。FP32 的 `amp_scaler` 两侧都是空值；FP16 读取缺失 scaler 时会报错，未在本节实测 CUDA 混合精度。
- `checkpoint_manager.py:237–286,289–402,415–473,616–631,710–780` 使用同一步排他锁、同目录暂存、写入后同步、分片哈希及最后发布元数据。分词器快照按内容共用，模型和优化器文件有绑定 ID。元数据未发布的同名文件不可作为可加载步。突然断电后的实际磁盘持久性取决于文件系统与目录同步支持。
- SFT 在 `scripts/chat_sft.py:1208–1226,1441–1451,1574–1621,1749–1750,1912` 保存打包、监督、早停和各 rank RNG，另有终评报告。单任务 RL 在 `scripts/chat_rl.py:384–393,621–646,717–727` 区分尝试步和成功更新步。MID、蒸馏、DPO、RLVR 共用 `scripts/stage_train.py:434–444,483–505,559–565,579–611,650–654` 的输入与配置契约、局部采样器、队列和 CPU/CUDA RNG。这些阶段的状态格式不同，跨阶段初始化不能按同阶段精确续训处理。共享阶段代码没有普遍记录进程全局 Python / NumPy 状态，本次未修改该入口。

### 扩展复核的修改前记录

- CP5 · P1。BASE 第 1644 行保存 `training_policy.target_weighting=global_valid_token`，恢复时第 511、801 行只检查其它策略，没有拒绝明确写成逐序列平均的记录。计划在恢复候选与优化器分片校验阶段拒绝已声明且不兼容的契约，缺少此字段的历史格式保持兼容。测试应确认显式拒绝，模型仅读不受影响。
- CP6 · P2。补查 H 风险时，`scripts/chat_sft.py`、`scripts/chat_sft_core.py`、`tests/test_sft_early_stopping.py` 修改前摘要前缀分别为 C5726132155EFF8F、9144F029936F5DFF、B7B6C8FE6238E99C。第 1756–1789 行的终评仍累计耐心，第 2352 行据此报告早停。WSL CPU 实跑一层随机模型，1 步计划、每步验证、耐心 1、最小改进值 1000，得到 `finished=(1, early_stopped)` 和 `patience_exhausted`。影响最终事件与报告解释，未发现该例少训。计划在 SFT 终评保留资格和最优判断、停止消耗耐心，测试固定步与有限 epoch 自然结束、真正提前停止及恢复。

### 扩展复核结果

- CP5 已修复。`nanochat/checkpoint_manager.py::_check_state_rank_alignment` 第 929–933 行核对 BASE 的有效目标加权契约。回归 `tests/test_checkpoint_faults.py:281–292` 将临时步 2 元数据改为 `sequence_mean`。读取优化器明确报错，自动精确恢复回到旧格式步 1，仅使用模型仍可载入步 2。历史未声明的元数据无法据此推断原始训练的全部细节。
- CP6 已修复。`scripts/chat_sft.py:1774–1782` 将固定步耗尽、有限轮次已使用全部准入样本的状态传给 `scripts/chat_sft_core.py::advance_early_stopping` 第 226–283 行。后一个条件涵盖最后一个批次刚好填满、下一次读取才发现流结束的情况。终评仍进行资格和最优指标判断，未改善时不增加坏评数。`tests/test_sft_early_stopping.py:83–末尾` 在真实 CPU 子进程中验证相同耐心和阈值下的三条路径。固定 1 步和 1 条样本的有限轮次均为 `(1, complete)`、`accepted`，2 步计划仍在第 1 步返回 `early_stopped`、`patience_exhausted`。原有序列化恢复单测验证已有坏评数保留。

## 故障注入与执行记录

`tests/test_base_four_step_resume.py:146–末尾` 在真实 BASE 第 2 步完整发布标签后调用 `os._exit(75)`，确认自动恢复边界为 2。随后每次重开解释器，对同一临时目录显式恢复第 2 步并施加单一故障。以下为本地独立探针的退出码，持久测试断言非零、对应错误文本、没有第 3 步及以后的成功更新事件、已提交文件清单与逐文件 SHA-256 不变。损坏文件只在临时夹具中注入，之后恢复其备份再检查其余提交文件。选择完成发布的边界，是因为在 SIGTERM 安全边界恢复时允许合法补发未完成的周期验证和标签。

| 注入 | 退出码 | 观察结果 |
|---|---:|---|
| 损失加 NaN | 1 | 第 2 步之后的全局损失非有限，更新前拒绝 |
| 输出头梯度钩子乘 Inf | 1 | `NonFiniteGradientError`，FP32 全局范数非有限 |
| CPU 主动抛 `torch.cuda.OutOfMemoryError` | 1 | 累积失败可定位 rank 0 及异常类型，仅验证异常传播 |
| 预热从 2 改到 3 | 2 | 已冻结调度与用户参数冲突，在解析时拒绝 |
| 覆写临时 Parquet 内容 | 1 | 初始化数据流报 Arrow 文件尾错误 |
| 覆写临时优化器文件 | 1 | 分片与清单不符，拒绝恢复 |

另外，`tests/test_checkpoint_faults.py:249–278` 在权重和优化器已替换但元数据尚未发布时强退，旧步字节保留，未提交新步不可读，再次发布成功。第 324–355 行用两个 Gloo 进程，在空间预检期间让 rank 1 直接退出，rank 0 收到通信异常，没有任何已发布权重或元数据。同文件还有两个位置的 ENOSPC 模拟、并发写入、缺片、单 rank 写失败与隔离坏提交测试。可捕获异常能执行清理，进程级强杀可能留下暂存目录或不可选的孤立载荷，其空间回收未在本次更改中处理。

### WSL 定向复验

```bash
export PATH=/home/dev/.cache/ncaudit.mEbnHQ5m/disabled:$HOME/.venvs/nanochat-fa2-cu128/bin:$PATH
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=.:tests HF_HUB_OFFLINE=1
python -B -m pytest -q -p no:cacheprovider tests/test_checkpoint_faults.py tests/test_checkpoint_manager.py tests/test_base_four_step_resume.py tests/test_base_signal_resume.py tests/test_campaign.py tests/test_dataloader_resume.py -rs --tb=short
python -B -m pytest -q -p no:cacheprovider tests/test_base_four_step_resume.py -rs --tb=short
python -B -m pytest -q -p no:cacheprovider tests/test_sft_early_stopping.py tests/test_checkpoint_faults.py::test_base_target_weighting_contract_is_required_for_exact_resume tests/test_text_integrity.py::test_sampled_lr_grid tests/test_training_config.py::test_base_lr_reaches_final_fraction_on_last_update tests/test_chat_sft_core.py::test_cpu_gloo_empty_rank_and_short_final_accumulation tests/test_chat_sft_core.py::test_packing_aligns_shifted_targets_document_ids_and_padding tests/test_chat_sft_core.py::test_committed_schedule_clamps_and_effective_token_scaling tests/test_chat_sft_core.py::test_warmup_keeps_first_update_and_never_exceeds_peak tests/test_chat_sft_core.py::test_repeating_all_invalid_source_yields_bounded_empty_batch tests/test_training_stability.py::test_remote_overflow_lowers_scale_on_all_ranks_before_retry tests/test_reasoning_weighted_distributed.py::test_weighted_objective_accumulation_with_unequal_ranks_and_empty_peer tests/test_document_boundaries.py::test_packing_masks_only_cross_document_targets_and_replays tests/test_document_boundaries.py::test_bos_only_documents_yield_zero_targets_for_global_window_decision tests/test_chat_rl_rollout.py::test_rl_targets_include_sampled_eos_and_exclude_prompt_tool_and_padding tests/test_training_config.py::test_flops_budget_never_rounds_up -rs --tb=short
```

| 执行时点 | 结果 | 解释 |
|---|---|---|
| CP1–CP4 后的第一组 | 121 通过，1 跳过，131.56 秒 | `tests/test_checkpoint_manager.py:201` 旧模型 CUDA 参数化分支无可见 GPU。此时尚未加入六类恢复失败的持久测试与 CP5、CP6。 |
| 加入六类失败保护后的第二组 | 2 通过，71.93 秒 | 重跑四步对照，并在另一用例中进行六次独立恢复失败注入。 |
| CP5、CP6 后的第三组 | 37 通过，31.58 秒 | SFT 实训、契约冲突、训练目标、调度和早停定向回归。 |

三批结果有交集，第一条命令在最终源码中会收集更多测试。测试文件早期行号是对应执行时的定位，新增 CP5 后 CP2 的测试位于 296–321 行，CP4 位于 324–355 行。以上未模拟真实断电、节点网络分区、跨文件系统一致性、CUDA 异步故障、NCCL 进程故障、CUDA 图捕获、低精度恢复或多卡位级轨迹。多进程 CPU 结果仅说明当前 Gloo 条件下的失败传播与发布保护。
