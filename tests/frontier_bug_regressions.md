# 训练升级缺陷回归索引

2026-12-25 · 单进程 CPU，训练轨迹至多四次更新。覆盖范围依据[训练升级缺陷清单](../docs/frontier_llm_upgrade/05_BUG_AUDIT.md)、[首批受控实验](../audit/controlled_experiments/README.md)和 [A800 续验记录](../实验报告/训练性能与显存/d32_a800_disk_rehearsal.md)。下表的数字按 pytest 展开参数计算，不能用来推断独立缺陷数。

## 如何运行

在 WSL 或 Linux 的项目环境进入仓库根目录。需要 Git、项目测试依赖、原有 [BASE 恢复夹具](test_base_four_step_resume.py)、[复跑器](frontier_replay.py)和[被否决的候选补丁](../experiments/frontier_dsa/candidate.patch)。脚本限制为 CPU，未启用编译或联网取模型。

```bash
bash tests/run_frontier_regressions.sh
```

该命令包含常规测试与两份严格复现文件。存在超差时 pytest 返回非零，未使用 xfail、跳过或放宽原阈值。普通 pytest 自动收集下表前七组。两组独立复现实验需要显式指定文件或运行上面的完整命令。查看逐步数值可加环境变量 `PYTEST_ADDOPTS=-s`。

|用例文件|项数|缺陷和判断依据|
|---|---:|---|
|[数据与评测](test_frontier_data_regressions.py)|14|两组种子检测位置、动词和数值排序捷径，排查历史回答泄漏。篡改标签后重算散列、协议降级均拒绝。外部逐题回执核对候选、协议、数据分区、沙箱、重排、空答和评分期间的文件替换|
|[阶段衔接](test_frontier_stage_regressions.py)|13|跨主题多轮去重后 63/64/65 个文档。区分回放、掩码、主源与重复文档。检查 12K 完整微批、冻结 SFT 一轮与固定预算冲突、恢复计数和缺终点评测时禁止晋级|
|[运行时与检查点](test_frontier_runtime_regressions.py)|8|隔离器探测成功后丢失或拒绝执行，离线 FA3 缺依赖或缓存及修复后重试，相同步数的模型或优化器被其他检查点及其合法清单条目替换|
|[DSA 分支与更新](test_frontier_dsa_regressions.py)|9|4096/4097 长度与双样本 2896/2897 元素界限分别触发。在 4097 上逐块验证尾行和反向重算，检查四步 Loss、梯度、更新、AdamW、Muon 和最终 logits。注入历史级别的更新和状态偏差，验证常规 CLI 拒绝 dsa-block|
|[GDN 与梯度归约](test_frontier_precision_regressions.py)|6|7/8/127/128/129 长度前向与五项输入梯度对照独立 FP64 递推，关键卷积项用中心差分复核，故意错移衰减梯度。分组无重漏，分别检查 FP64 平方和及优化器真实 FP32 归约顺序|
|[溢出与断点](test_frontier_replay_regressions.py)|1|BASE 正常四步对比带 0/1/2/0 次溢出的 2+2。额外拒绝重放模式漂移和第三步三次连续溢出，确认没有新提交。预检报告逐份对照磁盘，跨进程只允许预检文件名和时间变化|
|[Indexer 晋级](test_frontier_indexer_regressions.py)|4|真实单步训练、稀疏验证后，仅替换验证统计。缺失、历史值 0.213462、略小于 0.5 都禁止发布，等于 0.5 则重载并确认索引器参数发生变化|
|[原精度判据](reproduce_frontier_precision.py)|2|原 FP32 串行与分块 VJP 逐元素比较，FP64 分组与 FP32 全局范数平方跨精度对照|
|[原分块候选](reproduce_frontier_dsa.py)|1|临时源码副本应用补丁，在同一份数据上逐次确认真实训练分支。两个后端各做四步对 2+2 逐位恢复，再按原阈值比较两后端四步训练状态|

## 修改前记录与风险

- 基线为 main `cd653c842443d208b06b96d3e91307753fcd1327`，起始与 origin/main 无提交差。已有检查点、离线模块、阶段入口、训练运维、其他测试与文档的修改和未跟踪文件。工作区仍有并行变动，结论绑定被测快照，未重置用户文件。此次仅新增 tests 文件及隔离日志，不改生产逻辑和正式默认值。
- 运行期间工作区并发提交 `24a90db`，已收录九份新增 Python 测试、一份运行脚本和原有候选补丁。本任务没有执行暂存、提交或推送。首轮结束时发现四个本地入口有变动，涉及 base_train、launch_text、sft_cycle 和 training_cycle。取当前相关源码，在另一隔离目录复验。
- 假设包括主源计数与重复率口径错位、终点与恢复状态错配、看似有效的清单混入其他运行、重试重复提交、稀疏分支切换或归约次序掩盖更新差异。按入口和失败点分别注错，以拒绝非法输入、正样例可重载、训练状态逐步对照和保留既有失败为验收条件。
- 入口链路包括 prepare_formal_data.mid_rows → Exposure → supervision_report，launch_text → sft_cycle → training_cycle，capability_tasks → verifiable_tasks，strict_evidence.collect → 重评分及重验文件，score_case → sandbox，resolve_attention_backend → FA3 加载。
- 训练链路包括 base_train → dataloader → GPT → DSA 分支、重算及反向 → unscale → 重试或 MuonAdamW → 曝光提交 → 保存和重载。另测 chunk_delta → RMS 门控 → 反向，LayerMonitor → 梯度归约与优化器，indexer_train → IndexTeacher → 验证门槛 → save_checkpoint。
- 新风险在于子进程钩子和测试夹具与源码耦合。CPU 溢出用例只在子进程把 GradScaler 安装为 CPU 版本，保留实际重试循环。构造点变动直接报错。沙箱和 FA3 的异常由替身触发。临时数据与候选源码由 pytest 隔离，候选不写回工作树。撤回这些新增文件不影响训练。

## 实测结论

**完整严格套件 FAIL**。本机没有可用 WSL，使用已有云端 Linux 的隔离目录 `bugrev1731`、`verify1747` 和 `verify24a90db`，Python 3.11.10、PyTorch 2.9.1+cu128、pytest 9.2.0。CUDA 设备已隐藏，未使用 A800 或实测 CUDA 运行时。单线程、合成数据、非编译模式。没有调用正式训练数据。

|执行项|结果|原始证据|
|---|---|---|
|既有定向基线|59 通过，按 CPU 单进程范围排除 3 项|[命令](../outputs/frontier-1645/bugtests/bugs_pre.sh) · [日志](../outputs/frontier-1645/bugtests/raw/bugs_pre.log)|
|Indexer、重算、近重复和恢复|21 通过，部分与下行重叠|[命令](../outputs/frontier-1645/bugtests/bugs_extra.sh) · [日志](../outputs/frontier-1645/bugtests/raw/bugs_extra.log)|
|新增完整套件首轮|58 项，56 通过、2 失败、0 跳过，101.25 秒，退出码 1|[命令](run_frontier_regressions.sh) · [逐步结果](../outputs/frontier-1645/bugtests/raw/bugs_final.log) · [校验值](../outputs/frontier-1645/bugtests/raw/bugs_final.sha)|
|更新源码后的完整复跑|同一批 58 项，56 通过、2 失败、0 跳过，101.77 秒，退出码 1|[逐步结果](../outputs/frontier-1645/bugcurrent/raw/bugs_current2.log) · [源码校验值](../outputs/frontier-1645/bugcurrent/raw/bugs_current.sha) · [原始包](../outputs/frontier-1645/bugcurrent.tgz)|
|对齐 24a90db 后复验|同一批 58 项，56 通过、2 失败、0 跳过，100.74 秒，退出码 1|[逐步结果](../outputs/frontier-1645/bugpinned/raw/bugs_pin.log) · [源码校验值](../outputs/frontier-1645/bugpinned/raw/bugs_pin.sha) · [原始包](../outputs/frontier-1645/bugpinned.tgz)|

第二轮副本与 `24a90db` 有五处源码差异，涉及 local_recipe、training_ops 的 admission、mixture、runtime 及 chat_sft。最后一轮取该提交中的五个文件重新执行。对照该提交的 Git 导出，列入清单的 90 个文件中 39 个字节完全相同，51 个仅换行不同。新增九份 Python 测试和运行脚本与本地被测文件逐字节一致。未验证并行工作区后续提交，也未复查全仓所有文件。

- **P1 · FAIL**。GDN 在长度 127 时有 1/1536 个卷积梯度元素超差。`taps[203,0]` 绝对误差 3.6716461e-5，相对误差 2.5930358e-4，原标准 atol 2e-5、rtol 1e-4。独立 FP64 递推和中心差分检查通过。未证实反向公式错误。
- **P1 · FAIL**。DSA 的 FP64 分组范数平方 0.4947940125675953，优化器 FP32 归约后平方 0.49479053296295206，未达到原相对阈值 1e-6。两条路径各自的同精度检查通过。没有据此认定索引器参数遗漏或优化器损坏。
- **PASS**。CPU BASE 溢出与恢复时，重放输入仅按尝试次数重复，成功提交正好四次。逐步比较 Loss、有效监督、完整梯度、权重、优化器、LR、RNG、游标和曝光。GradScaler 随故障次数从 1024 降至 128。失败耗尽后从已提交边界恢复。预检报告跨进程存在差异，未声称原始文件全等。
- **PASS WITH LIMITATIONS**。长度 4097，CPU 两种实现均通过各自四步对 2+2 的严格训练重放。两组四步累计有效目标 29250，每目标 Loss 从 5.578291 降至 5.151173，末步梯度范数约 2.23577，参数变化范数约 0.17379。跨实现逐步最大更新绝对差为 2.53e-8、1.19e-7、1.34e-7、1.19e-7，满足 atol 1e-6、rtol 1e-4。[历史 A800 第一步](../outputs/frontier-1645/raw/update_compare.log) 仍有 27 个更新元素超差。GPU 候选准入保持 **FAIL**。当前不复用该补丁训练。
- **P3 · 测试搭建**。首次事实样例少于生成器要求，现已覆盖全部基础操作。首次跨后端使用不同目录触发了正确的数据指纹拒绝，改为共享同一文件并继续逐字段检查。初始托管环境缺少工作目录变量，改用独立 tmux 实例。首次增量包校验时传输尚未结束，[校验拒绝](../outputs/frontier-1645/bugcurrent/raw/bugs_current.log)后等待散列匹配再解包。历次日志、命令与源文件摘要见[原始包](../outputs/frontier-1645/bugtests.tgz)。重复执行不累加。

## 九类历史风险及未验证范围

|规范|本轮覆盖和边界|
|---|---|
|4.1 CUDA 异步与生命周期|CPU 验证离线加载及错误传播。未验 CUDA 事件、异步释放或真实 GPU OOM|
|4.2 数值稳定性|逐项 VJP、错移注入、有限性及不同精度的归约。原始两个数值断言仍 FAIL|
|4.3 阶段训练|BASE 溢出、MID 监督、SFT 终点、Indexer 发布、奖励执行异常。未做全阶段质量训练|
|4.4 采样与上下文|12K 预算、长度和微批上限。未测推理采样分布|
|4.5 KV 与注意力|DSA 长度和元素安全边界、反向重算、独立文档和分块候选。未重测 CUDA KV、Prefill、Decode 或真实 FA3|
|4.6 检查点|异源同一步、信号退出、失败重启、报告与状态。未做 D32 落盘、断电或异机恢复|
|4.7 数据与词表|分组去重、近重复、事实泄漏及回执绑定。未扫描全量正式数据，未变更词表|
|4.8 分布式与优化器|单进程 Muon 动量、二阶状态和 AdamW 两阶矩。按要求未运行分布式验证|
|4.9 性能与代码质量|常规路径与失败样例分开记录，无生产性能改动。原始和新增吞吐、显存、训练耗时及变化率均未实测|

相关既有用例保留在 [MID/SFT](test_frontier_mid_sft.py)、[Indexer 重算](test_indexer_observer.py)、[近重复](test_near_overlap.py)、[恢复故障](test_base_four_step_resume.py)、[落盘注错](test_checkpoint_faults.py)、[曝光](test_exposure_audit.py)、[单卡重放](test_gpu_four_replay.py)、[KV](test_kv_cache_gpt.py)、[融合内核](test_full_sequence.py)和[真实奖励隔离](test_reward_system.py)。列出供排查，不表示本轮全部执行。
