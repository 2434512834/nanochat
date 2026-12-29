# LCCC BASE 端到端工程验收（2026-12-29）

## 结论与边界

本轮在云端以 ModelScope `OmniData/LCCC` 的 `raw/LCCC-base-split.zip` 为唯一语料，从零训练 16,384 词 Tokenizer、随机初始化 43,253,760 参数 Dense BASE，并在修复末步学习率后重新完成 1,000 次 CUDA BF16 优化器更新。训练、独立 Validation/Test 评估、训练侧缓存跨进程一致性和真实数据断点恢复有实际执行记录。最终工程验收为 **PARTIAL**：正式训练链路通过，锁定依赖环境和全仓库回归未通过。**这属于 BASE 工程链路验收，不是模型能力达标或充分预训练的证明。**生成样本仍有明显重复和格式问题。

后续按要求移除了当前源码中的 Fair Packing 调度和配置。本报告中的 1,000 步 Run1/Run2 是移除前的历史验收；移除后在真实 LCCC 上重新执行了 2 步 CUDA BF16 BASE 冒烟训练及定向回归，结果见 `outputs/fair-packing-removal/validation.json`。不能把历史 1,000 步结果当作移除后源码的完整重训结果。

本轮没有访问或修改 GitHub。源码基线为本地 `e900c587495d74bd831ca54bd55d7a02fd90ccef`；工作区原有未提交的长上下文修改得到保留。本轮新增或修改了 `scripts/prepare_lccc_raw.py`、`scripts/eval_base_split.py`、`scripts/accept_lccc_base_cache.py`、`scripts/accept_lccc_resume.py`、`scripts/audit_lccc_derived.py`、`scripts/accept_lccc_overfit.py`、`scripts/generate_lccc_base_samples.py`；转换、评估和恢复比较器各有最小回归测试。源码状态及文件哈希在 `00_baseline/git_state.json`，云端训练关键文件哈希在 `00_baseline/training_source_state.json`。云端训练使用了同一源码快照加 `/hy-tmp/sitecustomize.py` 的 PyTorch 2.4 兼容层，其原样复现副本见 `scripts/cloud_torch24_compat/sitecustomize.py`，SHA256 为 `70b8677860950f30777b1135968f0d90ab6ac9000f302e16786cbea12a43fe2b`。兼容层仅用于补齐云镜像与项目声明的 PyTorch 2.9.1 API 差异，因而结果不能冒充原依赖版本的验收。

本地给定的 `D:\Python\nanochat` 和 `D:\LLM数据集\LCCC-base-split` 在当前执行环境均不存在。实际本地仓库为 `C:\Users\admin\Documents\ChatGPT\nanochat`；原始数据、Parquet、缓存和权重存于云端 `/hy-tmp`，未纳入 Git。云端实测 GPU 为 **RTX 3090 24 GB**、8 核 CPU、31 GB RAM，并非先前提及的 RTX 4060 Ti；显存、吞吐和精度结论仅对应这台 3090。完整环境快照见 `00_baseline/environment.json`。

GPU 驱动实测为 `530.30.02`，`nvidia-smi` 显示 CUDA 12.1。尝试获取项目声明的 PyTorch 2.9.1 时，其默认包拉取 CUDA 12.8 组件；在安装前停止，保留已验证的 `torch 2.4.0+cu121` 环境供本轮结果复核。因此项目锁定依赖环境仍需另行验收。

## 数据来源与准入

| 项目 | 实测值 |
| --- | --- |
| 来源 | [ModelScope `OmniData/LCCC`](https://www.modelscope.cn/datasets/OmniData/LCCC), revision `f10e2a940db862dd744a4f92faa4c90f58f4c567` |
| 授权标签 | `LCCC Custom`（记录了数据页标签，未作进一步权利解释） |
| 唯一下载文件 | `raw/LCCC-base-split.zip`, 373,644,227 bytes |
| 归档 SHA256 | `f5203511cd8d6a608008af0aa290aa516d983abc16aa510471e3c4ee6bca7886` |
| 原始行数 | Train 6,820,506；Validation 20,000；Test 10,000 |
| 准入后行数 | Train 6,692,291；Validation 19,986；Test 9,971 |
| 拒绝行数 | 128,258；其中跨 split 重复 31,342，split 内重复 96,916 |
| 准入 | 派生 Manifest 校验通过；独立 BASE split 扫描通过，最终跨 split 重复为 0 |

只下载了此归档，没有镜像整个 ModelScope 数据集。源文件 SHA256、转换清单和隔离统计见 `outputs/lccc-base-acceptance/run1/00_baseline/source_manifest.json`、`01_data/dataset_inventory.json`、`01_data/split_isolation_report.json`。数据转换复用 `data.cli convert` 的原始轮次保留及 session isolation；原始 JSON 未被改写。`scripts/prepare_lccc_raw.py` 原先把参考行数当成强制真值，现按实际 EOF 流式计数并保留参考数量作说明；对应的最小回归测试覆盖实际数量不同的合法归档。

派生数据全量扫描（`01_data/accepted_quality_scan.json`）和 Manifest 行数完全一致：Train 373,333,754 字符、818,068,367 UTF-8 字节、19,667,511 轮；Validation 1,328,280 字符、56,881 轮；Test 680,605 字符、28,929 轮。三份 split 均无空文本、空白文本或无效 turn 列。Train 文本长度 P50/P90/P95/P99/最大值为 42/110/146/243/1533 字符；Validation 为 49/131/173/285/619；Test 为 51/133/177/293/585。此处统计的是**准入后的派生数据**；原始数据的重复项和隔离项另由转换报告对账。

## Tokenizer、缓存与数据加载

Tokenizer 仅从准入后的 Train 抽样 810,199 篇、50,000,000 字符、109,341,348 UTF-8 字节训练，约占准入 Train 字符的 13.39%；`seed=42`、`doc-cap=10000`。词表 16,384，Snapshot SHA256 `1cc33265e9b2c944cb4ad2e32e868fb6d58c098e71a37e742e2db8a0da86b7d6`，训练 Manifest 身份 SHA256 `5773dc37580da65c8f7c062be15985e6a89ef93bf7bfc485a7dc45b8b413fec3`。样本流复核、代表性字符串往返、Token 范围及不同线程数批量编码一致性通过；这不等同于对所有合法 Unicode 的穷举证明。Test 未用于训练词表或选型。

在独立 Validation 的前 4,000 篇上，`scripts.bench_tokenizer_zh.text_metrics` 对每篇完成普通 Token、批量、流式和单 Token 字节往返校验，4,000/4,000 通过；532,163 UTF-8 字节被编码为 143,599 Token，即 **3.7059 bytes/Token**。预设的中文、混合文本、数字、标点、Unicode、控制标记字面量及空字符串探针也通过；细项见 `02_tokenizer/validation_compression.json`。该压缩比只代表此 Validation 抽样。

使用正式 BASE Loader 对真实 LCCC 比较禁用缓存、空缓存、跨进程热缓存及恢复读取，首四批的 Input、Target、Mask、文档引用和顺序 SHA256 全部一致；有效监督 Token 分别为 252、250、252、252。缓存只按需生成 **1,134 条、323,584 bytes**，未声称全量 Train 被预编码。四批耗时：关闭 0.907 s、冷缓存 2.071 s、热缓存 1.694 s；此小样本和进程启动口径下热缓存没有加速，不能推断全量收益。`04_dataloader/packing_metrics.json` 保存了文档边界、Padding、监督和边界屏蔽计数。

## 训练与评估

计划在正式训练前冻结于 `00_baseline/acceptance_plan.json`。模型为 Dense MHA、8 层、d=512、8 个 Q/KV heads、FFN=1472，SDPA，原生 RoPE，独立文档，context 1024，micro batch 4、global batch 4096、无梯度累积，BF16，MuonAdamW，模型及 shuffle seed 均为 42。没有载入历史模型权重。训练经 `scripts.base_train` 正式入口执行。

| 指标 | 实测值 |
| --- | ---: |
| 参数量 | 43,253,760 |
| 优化器更新 | 1,000 / 1,000 |
| 输入 Token | 4,096,000 |
| 有效监督 Token | 3,950,236 |
| 第 1 / 1,000 步 Loss | 9.704006 / 5.380764 |
| Validation BPB（step 0 / 1000 的训练期探针） | 3.743968 / 2.586922 |
| 稳态吞吐 | 40,665 input Token/s |
| 峰值 CUDA allocated / reserved | 1,725.21 / 1,988 MiB |
| 初末模型参数 L2 差 | 2,428.297591；43,240,142 / 43,253,760 参数元素改变 |

完整逐步指标在 `06_base_training/metrics.jsonl`，模型配置、精度、优化器计划、实际 SDPA 后端和预检记录在 `06_base_training/config.json`。终点模型文件 SHA256 `5a9583d323a08ad872cf7093a98af751341b72dfafc3077c4bc6f326bd1ea908`；权重留在云端 `/hy-tmp/lccc-run1/base_checkpoints`。3090 训练采用 PyTorch 2.4.0+cu121、CUDA 12.1 的兼容环境。

![1,000 次真实训练更新的 Train Loss 和 Validation BPB](../outputs/lccc-base-acceptance/run1/06_base_training/loss_curve.png)

独立学习能力检查使用准入后的同一真实 LCCC Train Batch，在 CUDA SDPA 上以 4,620,288 参数小模型执行 50 次更新；该批 252 个有效监督目标的 Loss 从 9.704270 降到 0.405976，梯度全程有限。测试独立于正式 43M 模型，其权重未并入正式训练；逐步曲线见 `09_performance/overfit.json`。

最终 checkpoint 的独立完整 split 评估：Validation 19,986 篇、715,936 有效目标，CE 6.708701、PPL 819.506、BPB 2.615234；Test 9,971 篇、366,799 有效目标，CE 6.694761、PPL 808.161、BPB 2.609000。评估只读各自 split，`scripts/eval_base_split.py` 使用项目原有 `evaluate_bpb` 并在同一次前向统计 CE；有限性和 split 耗尽得到校验。`08_evaluation/generation_samples.jsonl` 包含固定 prompt 的实际生成结果；文本质量未达可用对话水平。

## 断点恢复与失败记录

独立的真实 LCCC CPU FP32 小模型实验比较了 4 步连续训练，以及第 2 步保存 checkpoint 后以退出码 75 强制结束进程并从 checkpoint 续到第 4 步。最终 16 个模型 Tensor、10 个优化器 Tensor、Loader 游标、训练循环状态、Validation 指标和 Tokenizer 指纹完全一致，最大绝对误差为 0。该实验证明小模型精确恢复；正式 43M GPU 训练的终点 checkpoint 已重新加载用于 Val/Test 评估，但没有做同配置 1,000 步的双轨逐位比较。`07_resume/comparison_rechecked.json` 为有效比对结果。

真实失败没有删除：

1. 第一轮 Smoke 在云镜像 PyTorch 2.4 缺失仓库使用的新版 API 时退出 1；加入独立兼容层后 20 步 Smoke 通过。正式训练仍受此环境偏差限制。
2. 独立评估脚本初版假定二维 Loss，实际模型返回扁平 Loss，触发 `IndexError`；现统一展平 Loss 和标签，3 项回归通过，Val/Test 完整复评通过。
3. 恢复比较器初版把累计 wall time 当成语义状态，误报不一致；现只排除 wall time，其余状态逐项比较，比较器回归与现存 checkpoint 复核通过。原始失败记录仍在云端。
4. 项目全量 `pytest -q` 首次收集失败：缺少 `openpyxl` 引起 3 项错误，另有历史 `docs/audit_20261215/test_audit.py` 从 `scripts.chat_sft_core` 导入已不存在的 `lr_multiplier`。`openpyxl` 已安装；再次完整收集得到 6,805 项、1 个同一历史错误。历史审计测试尚未修复，不能报告全量回归 PASS。
5. Run1 第 1,000 次实际更新的 `lr_multiplier` 为 `0.05146153846153847`，配置终点应为 `0.05`。根因是训练循环用零起点索引 999 调用调度函数，终点 1,000 从未应用。已在本地修复 BASE 最后一次实际更新和预检边界，并加强四步恢复测试；Run2 已从随机初始化重训 1,000 步，结果见下文。

专项回归在兼容层环境得到 **215 passed, 1 skipped**。首轮 6,731 项核心测试在 52% 处的编译/多进程等待中长时间无进展，保留日志并以 `pytest-timeout` 逐测试 120 秒上限重跑。重跑实际结果为 **6,299 passed、301 failed、131 skipped**，未观察到 `pytest-timeout` 自身报出的超时失败。所有 301 个失败 Test ID 均列于 `10_regression/failures.tsv`，涉及 89 个测试文件；完整异常堆栈在 `10_regression/core_timeout.log`，按文件计数在 `failure_groups.json`。仅凭 Test ID 不能把全部失败归因于同一原因。可确认的环境相关例子包括该环境缺少 `triton.language.topk` 与 `GPT.set_submodule`、云镜像缺少 `/usr/bin/bwrap`，以及 GPU 预检夹具与实际解析后端不符。其他失败保持未分类。不可用专项结果代替全量通过。

## 分项判定（Run1 原始结果）

| 项目 | 状态 | 证据与限制 |
| --- | --- | --- |
| A01 环境 | PARTIAL | 3090 上 CUDA/BF16 可运行；云镜像 PyTorch 2.4.0 与声明的 2.9.1 不符 |
| A02 数据清点 | PASS | 单文件归档及三个原始 JSON 的大小、SHA256、行数已记录 |
| A03 数据隔离 | PASS | 31,342 个跨 split 重叠被隔离；准入数据独立检查为 0 |
| A04 数据转换 | PASS | 正式 Parquet、Manifest、turns 和来源位置均保留 |
| A05 Tokenizer 从零训练 | PASS | 只用准入 Train，Snapshot 和抽样流指纹已保存 |
| A06 编码解码 | PARTIAL | 预设探针和 Validation 4,000/4,000 往返正确；未穷举所有合法 UTF-8 |
| A07 Tokenizer 持久化 | PARTIAL | 保存、跨进程重载和抽样流复核通过；篡改拒绝未单独实测 |
| A08 Token Cache | PARTIAL | SQLite 跨进程复用通过；完整失效矩阵和并发损坏恢复未执行 |
| A09 缓存等价性 | PASS | 关闭、冷、热、恢复的实际 Batch 哈希一致 |
| A10 Packing | PARTIAL | Best-Fit 的监督、Padding 和边界计数有证据；其他打包策略未做同等验收 |
| A11 数据恢复 | PASS | 缓存测试后续批次及独立续训 Loader 状态一致 |
| A12 BASE 初始化 | PASS | 正式随机初始化，43,253,760 参数，无历史权重 |
| A13/A14/A15 Forward/Backward/Optimizer | PASS | 1,000 次真实 CUDA BF16 训练、有限 Loss 和梯度、参数明显改变 |
| A16 LR Scheduler | FAIL | Run1 第 1,000 次实际更新使用 0.0514615；目标为 0.05，Run2 待复验 |
| A17 Smoke | PASS | 独立真实 LCCC 20 次更新成功，初版兼容性失败另记 |
| A18 正式训练 | PASS | 预冻结 1,000/1,000 次更新、4,096,000 输入 Token |
| A19 Checkpoint | PASS | 模型、优化器、元数据文件哈希及终点重新加载评估 |
| A20 Resume | PARTIAL | 真实 LCCC CPU FP32 小模型逐位相同；正式 43M GPU 未做双轨逐位恢复 |
| A21/A22 Validation/Test | PASS | 完整独立 split 的 CE、PPL、BPB 和目标数 |
| A23 模型学习 | PASS | 正式 Validation BPB 降低；独立固定真实批量 Loss 9.704→0.406 |
| A24 中文生成 | PARTIAL | 生成入口、Token 范围、解码正常；文本有机械重复和格式问题 |
| A25 性能 | PARTIAL | 正式吞吐与显存、四批缓存口径已测；完整同配置多轮对照未完成 |
| A26 专项回归 | PARTIAL | 215 passed/1 skipped；基础测试通过，其他模块失败需分类 |
| A27 全量回归 | FAIL | 初次完整收集出现 4 项错误，核心全量回归仍有失败 |

Run1 四项总判定：数据与 Tokenizer 工程链路 **PARTIAL**（仍缺完整失效矩阵）；Dense BASE 的 1,000 次更新确实完成，但末步 LR 验收 **FAIL**，精确恢复 **PARTIAL**；学习与独立评估 **PASS**、生成质量 **PARTIAL**；全仓库回归 **FAIL**。Run1 原始指标与失败记录保持不变。

## Run2 修复后云端验收

Run2 计划在训练前冻结于 `outputs/lccc-base-acceptance/run2/00_baseline/acceptance_plan.json`，使用同一准入数据、Tokenizer、随机种子与 43,253,760 参数 Dense MHA 配置，从零初始化重新执行 1,000 次更新。修复后的源码哈希、最终本地工作区状态分别见 `00_baseline/lrfix_source.sha256`、`00_baseline/local_final_source_state.json`。本地修改未提交；Git 基线仍为 `e900c587495d74bd831ca54bd55d7a02fd90ccef`。这轮只调整 BASE 最后一次实际更新的 LR 值及其预检，未修改 Run1 记录。

| Run2 指标 | 实测值 |
| --- | ---: |
| 优化器更新 | 1,000 / 1,000，顺序连续 |
| 输入 / 有效监督 Token | 4,096,000 / 3,950,236 |
| 第 1 / 1,000 步 Loss | 9.704006 / 5.381137 |
| Validation BPB 训练期探针（step 0 / 1,000） | 3.743968 / 2.586979 |
| 最后一次实际 LR multiplier | **0.05 / 目标 0.05，PASS** |
| 最后一步梯度范数 | 0.710276，有限 |
| 初末模型参数 L2 差 | 2,428.268362；43,240,087 / 43,253,760 个元素改变 |
| 稳态吞吐 | 37,826 输入 Token/s |
| 峰值 CUDA allocated / reserved | 1,598.33 / 1,636.00 MiB |

Run2 的完整逐步记录、梯度和参数更新抽样、模型配置及 checkpoint 哈希在 `06_base_training`；终点模型 SHA256 为 `0cc8f849246a15939682fd61660ac09a8ebbc711d0845ca9b6d546c26e1e8687`，优化器 SHA256 为 `b526317845bc10695df6cee1cae55f2ce36778907ccedf750645548117ed33c5`。权重只保存在云端 `/hy-tmp/lccc-run2/base_checkpoints`。Run1 与 Run2 的 58 个初始模型 Tensor 逐位相同，全部监督目标数一致，前 999 步 LR 相同；两轮 CUDA Loss 并非逐位相同（989 步不同，最大绝对差 0.001750），不能声称差异仅来自末步 LR。对比详见 `06_base_training/run1_run2_trajectory_comparison.json`。

![Run2 的 1,000 次实际训练更新及验证 BPB](../outputs/lccc-base-acceptance/run2/06_base_training/loss_curve.png)

Run2 终点 checkpoint 经独立进程载入并完整评估：Validation 19,986 篇、715,936 个有效目标，CE 6.709388、PPL 820.068、BPB **2.615501**；Test 9,971 篇、366,799 个有效目标，CE 6.695495、PPL 808.754、BPB **2.609286**。固定 prompt 的真实生成结果在 `08_evaluation/generation_samples.jsonl`，仍存在重复和格式问题。独立真实 LCCC CPU FP32 小模型续训在第 2 步强制退出，以退出码 75 结束，重启后继续至第 4 步；模型 16 个 Tensor、优化器 10 个 Tensor、Loader 游标、循环状态和 Validation 均逐位相同，最大绝对误差 0。该结果不能扩展为 43M GPU 双轨逐位恢复的证明。

修复后 LR 专项预检为 **39 passed**。较宽的针对性套件为 **80 passed、9 skipped、3 failed**；三项严格回放测试在训练启动时均因云镜像 PyTorch 2.4.0 缺少 `torch.compiler.set_stance` 而失败，其堆栈在 `10_regression/focused_final.log`。Run1 的完整核心回归仍为 **6,299 passed、301 failed、131 skipped**，全量 `pytest` 收集仍有一项历史审计测试导入错误。因此最终工程验收为 **PARTIAL**：正式 BASE 训练、末步 LR、完整独立评估及小模型真实数据恢复通过；锁定依赖环境、完整缓存失效矩阵、生成质量及全仓库回归尚未通过。逐项机器可读结果在 `outputs/lccc-base-acceptance/run2/acceptance_summary.json`。

## 复现入口

完整命令及路径变量在 `scripts/reproduce_lccc_base_acceptance.sh`。该脚本下载指定 ModelScope 单文件并校验 SHA256，然后执行正式数据转换、Tokenizer 训练、1000 步 BASE 训练、两份独立评估、缓存和恢复测试。复现需要足够的 `/hy-tmp` 空间、CUDA GPU 和 Python 依赖。`tmux` 可按以下方式让工作在 SSH 断开后继续：

```bash
tmux new -d -s lccc-base 'cd /hy-tmp/nanochat && bash scripts/reproduce_lccc_base_acceptance.sh /hy-tmp/lccc-replay > /hy-tmp/lccc-replay.log 2>&1'
tmux attach -t lccc-base
```

本地证据目录为 `outputs/lccc-base-acceptance/run1` 和 `outputs/lccc-base-acceptance/run2`。Run2 的精确复现命令见 `run2/reproduce_run2.sh`；完整从 ModelScope 下载并转换的入口仍为 `scripts/reproduce_lccc_base_acceptance.sh`。本地仅含 JSON、日志、曲线、Tokenizer 产物和测试证据；原始语料及模型权重留在云端。`/hy-tmp` 为实例本地临时盘，实例停止或迁移后可能失效。
