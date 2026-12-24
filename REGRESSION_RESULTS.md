# 清理前后回归验收

**PASS WITH LIMITATIONS** ｜ 按用例去重后，2,004 项通过，0 项失败，1 项跳过。 主测试、历史文档测试和离线 Qwen 测试分开执行，按测试模块和参数化用例名去重。临时探针、重复执行与子进程内部断言不另计数。结果未覆盖生产集群和长期训练。

## 基准与环境

所有 Python 命令在 WSL Linux 执行。单张 NVIDIA GeForce RTX 4060 Ti 16 GB，驱动 621.47，PyTorch 2.9.1+cu128，Python 3.12.3，pytest 8.4.2，FlashAttention 2.8.3。使用本地 FLA 0.6.2 与离线内核缓存。临时依赖目录提供 ijson、Pillow、openpyxl、jsonschema、xlrd、xlwt。未卸载原环境依赖。锁校验由 uv 使用 CPython 3.10.20 解析。

| 快照 | 说明 | 排序后项目文件清单 SHA-256 |
|---|---|---|
| 初始 | `main@da6e4de` 及当时未跟踪的项目文件 | `e6543378bd2fe4ef8ed86bd51be3508469fef876e05d1c52006f488a24c2eb09` |
| A | 在 B 的隔离副本中反向应用清理补丁，保留同期其他改动 | `3c742f0a813ce6ef5e788fcd60c58a38fc8d84db4deaff9f310fe7e2bc950eb3` |
| B | 验收快照，含同期优化器导入修复，972 个文件 | `2e6a0f4d16c31d06757a9643db03c92c79a04352fc4e7cc73d3515b46a35d5b0` |

每个清单按相对路径排序，每行依次为原始字节 SHA-256、两空格、相对路径和 LF。A 与 B 恰有 34 条不同，正反补丁均做了检查。数值对照用 A/B，初始与最终套件之间还存在外部改动与可选环境差异。不能将通过数量的增长全部归于本次清理。

## 命令和测试记录

以下为验收命令。先激活上述 Linux 环境，设置 `TESTDEPS`、`FLA_PATH` 为临时依赖和 FLA 所在目录，`RESULTS` 指向独立结果目录。初始运行没有开启这些可选开关，使用原始环境加数据读取依赖，另行复测可选路径。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
export PYTHONPATH="$TESTDEPS:$FLA_PATH:$PWD/data:$PWD"
export NANOCHAT_4060_PYTHON="$(command -v python)"
export NANOCHAT_RUN_SFT_TRAJECTORY=1 NANOCHAT_RUN_CAMPAIGN_SMOKE=1
export NANOCHAT_RUN_PRECISION_MATRIX=1 NANOCHAT_TEST_FA3_RELOAD=1 NANOCHAT_TEST_TEXT_CHAIN=1
python -m pytest -q -rs --tb=short --junitxml="$RESULTS/verified.xml" tests data/tests data/data_auditor/tests
python -m pytest -q --junitxml="$RESULTS/vdocs.xml" docs/audit_20261215/test_audit.py
uv lock --check --offline
uvx --offline ruff check --no-cache --select F401,F811,F841,F842,F821,F822,F823,F601,F706,B012,B014,B016,B018,B025,SIM114,PLE0101 --output-format concise --exclude outputs .
```

历史文档和数据审计各有一个同名 `test_audit.py`。初次同时收集触发导入冲突，之后分别执行两组，未改收集规则。单独 Qwen 进程使用本地 Qwen3-0.6B 和 LCCC 分片，Python 3.12.3、torch 2.11.0+cu126、pytest 9.0.3、Transformers 4.57.6、bitsandbytes 0.49.2、PEFT 0.18.1。Qwen 在中间快照执行，测试文件及 Qwen 专用实现与 B 一致，未在 B 上再次运行全部离线模型测试。

```bash
export HF_HUB_OFFLINE=1 NANOCHAT_OFFLINE=1 WANDB_MODE=disabled
export QWEN_REGRESSION_DIR="$RESULTS/qwen" QWEN_REGRESSION_DATA="$LCCC"
export QWEN_REGRESSION_STEPS=3 QWEN_STRESS_REQUESTS=64
"$QWEN_PYTHON" -m pytest -q -rs --tb=short --junitxml="$RESULTS/qwen.xml" tests/test_qwen_live.py
```

| 运行 | 收集 | 通过 | 失败 | 跳过 | 秒 |
|---|---:|---:|---:|---:|---:|
| 初始主套件 | 1,941 | 1,879 | 11 | 51 | 475.25 |
| 初始历史文档 | 7 | 7 | 0 | 0 | 2.90 |
| 环境补齐后基线选测 | 134 | 124 | 9 | 1 | 46.63 |
| 首次整合主套件 | 1,958 | 1,928 | 3 | 27 | 832.01 |
| 同期入口和评测改动复测 | 285 | 285 | 0 | 0 | 232.90 |
| 旧版导入修复前主套件 | 1,987 | 1,959 | 1 | 27 | 687.01 |
| 启动器和阶段门槛复测 | 51 | 51 | 0 | 0 | 78.92 |
| 优化器、恢复和混合精度复测 | 144 | 144 | 0 | 0 | 110.20 |
| B 主套件 | 1,988 | 1,961 | 0 | 27 | 623.11 |
| B 历史文档 | 7 | 7 | 0 | 0 | 1.47 |
| 独立离线 Qwen | 26 | 26 | 0 | 0 | 679.65 |
| 后续教师与入口补测 | 56 | 56 | 0 | 0 | 107.27 |
| 教师样本长度校验更新后复测 | 44 | 44 | 0 | 0 | 56.84 |
| **最终去重** | 2,005 | 2,004 | 0 | 1 | — |

B 主套件的 27 个跳过项里，26 个离线 Qwen 用例已在独立环境实际通过。唯一仍未执行的用例是 `test_attention_fallback.py` 中 FA3 的 FP16 组合。该项目只为 BF16 选择 FA3，保留原有跳过条件。

B 固定后，工作区新增了教师入口、测试、数据和报告，另有两处调度入口更新。单独复制含这批更新的 979 个项目文件，用 `python -m pytest -q --tb=short -rs tests/test_{qwen4_teacher,cycle_gates,launch_text,training_cycle,text_lifecycle,text_curriculum_smoke}.py` 复核。56 项中 46 项与 B 重合，独有 10 项。B 加历史文档和离线 Qwen 去重为 1,994 通过、1 跳过，再计入新增 10 项。未在含新增教师代码的快照重跑其他全部用例。补测准备时路径过滤有误，部分 outputs 文件被复制到 WSL 临时目录。已停止该操作、删除不完整的临时副本并在重建前检查排除条件。原始输出未动。

 Qwen 环境出现 22 条第三方警告。缓存压力请求 64 次，GRPO 重放 3 步共 18 组，其中跳过 15 组。组内跳过不等同于 pytest 跳过，运行成功也不作为模型质量结论。清理期间另有一次隔离原型运行因同期改动取代了原型而主动停止，不计入任何完整运行。

语法检查逐一执行 `compile(path.read_bytes(), str(path), "exec")`，641 个 Python 文件通过。15 个 Shell 文件通过 `bash -n`。用 `importlib.import_module` 导入 21 个修改过的非训练入口实现模块。BASE、SFT、RL 三个会启动训练的入口通过进程或入口测试验证。锁文件校验通过。指定 Ruff 规则从 A 的 35 条降到 B 的 22 条，仍有 13 条 F401 和 9 条 F821，命令返回非零。没有启用自动修复或新增忽略规则。详见 [技术债](REMAINING_TECH_DEBT.md)。

后续教师输入增加了学生模型的长度检查。用 `python -m pytest -q --tb=short -rs tests/test_{qwen4_teacher,launch_text,training_cycle,cycle_gates}.py` 再次复测。这 44 项均包含在之前的用例计数中。

## 异常归因

| 编号 | 现象和级别 | 归因与处理 | 复核 |
|---|---|---|---|
| R1 | 验收脚本两项失败，P3 | 临时副本没有项目 .venv，设置显式解释器 | acceptance 与 SFT 轨迹合计 8 项通过，精度矩阵另 2 项通过 |
| R2 | CUDA 后训练四项后端不符，P2 | 入口在导入时写入环境，后续解析得到 SDPA，记录的后端为 FA3。采用工作区同期入口修复 | `test_post_train` 四种组合复核 |
| R3 | Qwen4 四项形状失败，P1 | 参考 GDN 门控布局与通道形状不一致。保留同期参考修复，清理仅改另一处被覆盖的衰减计算 | norm reference、local path、residual parity 和投影梯度对照 |
| R4 | 训练统计一项失败，P3 | 测试替身缺少 attention_head_dim，采用同期补齐的替身 | `test_training_stats` |
| R5 | 分片等价测试缺设备，P2 | 手动创建的 StageGroup 未设置 device。本次补 CPU 设备，明确先算完整模型参考值再比较分片 | `test_expert_upgrade` 10 项通过，无容差变化 |
| R6 | 生命周期与留出集两项失败，P2 | 同期评测准入加强后旧样本与开发集重合。保留同期独立样本和拒绝逻辑 | `test_run_matrix`、`test_strict_evaluation` |
| R7 | 历史 B 类 FP32 动量导入失败，P1 | 同期优化器校验把部分导入当作完整续训。采用工作区后续修复，保留 require_initialized 严格续训 | 原失败用例及新增 partial_fp32 测试均通过，拒绝负二阶矩及续训缺状态 |

以上级别描述发现时风险。R2、R3、R4、R6、R7 的源码修复不计入清理补丁。没有通过删除用例或削弱断言绕过失败。

## 九类历史风险

| 历史问题 | 关联 | 已执行的检查 | 结果和边界 |
|---|---|---|---|
| CUDA Stream、固定内存、异步生命周期 | 是 | `test_document_boundaries` 复用固定缓冲与 CPU 对照，`test_stage_prefetch`、`test_gpu_profiles` | 单卡通过。没有改变预取队列或事件时序，未做长期压力验收 |
| 数值稳定、精度、梯度 | 是 | `test_training_stability`、`test_precision_matrix`、FP8 过滤边界、裁剪与 NaN 拒绝 | 通过。FP8 层选择测试不代表所有 GPU 的 FP8 内核验收 |
| BASE、MID、SFT、RLVR 训练 | 是 | BASE 进程、SFT 轨迹、停止条件、课程、阶段链、CPT、KD、DPO、零监督 RL 跳过后恢复、LR 策略 | 小模型和阶段用例通过，未跑完整训练预算 |
| 采样、生成、上下文边界 | 是 | `test_engine`、上下文策略、固定提示贪心生成与解码停止 | 通过。无效 rollout 首轮参数见技术债 T1 |
| 注意力、KV Cache、推理 | 是 | FA2、FA3 与 SDPA 对照，GQA、滑窗、只读缓存、溢出不改状态、GDN 投影 | 适用用例通过，FA3 的 FP16 组合跳过 |
| Checkpoint 原子性与恢复 | 是 | `test_checkpoint_faults` 注入空间不足、并发发布、分片缺失与单 Rank 失败，BASE 信号续训、SFT 崩溃与 SIGTERM、历史动量 | 通过。未在生产共享文件系统模拟断电 |
| 数据、Tokenizer、采样与身份 | 是 | manifest 变化、数据指纹、跨文档目标、零目标批、秩内采样、打包布局、分词器身份和数据审计 | 通过。未重写真实训练分片 |
| 分布式与优化器 | 是 | 双 Rank Gloo、单 Rank 溢出、全局裁剪、参数更新前拒绝、专家分片等价、AdamW 和 Muon 状态 | CPU 双进程及单卡通过。多机 NCCL、真实多卡 ZeRO-2 未验证 |
| 性能与代码质量 | 是 | 哈希、AST、静态检查、CUDA 微基准、CPU 稳态窗口 | 数值等价，存在未清静态提示和计时噪声，生产性能未验证 |

另用 `python gloo_probe.py` 进行两进程故障注入。BASE、SFT、RL 三组事件中，只有主进程写入。写入异常时两端收到同一错误，主进程保留原异常，随后成功同步重试。两个模拟设备的四种溢出标志组合均完成归约，FP64 MAX 保留大值后的 0.125。真实 CPU GradScaler 用例中只有一个 Rank 出现无穷梯度，两端缩放系数同从 8 降到 4，重试后的梯度为 2。

## 数值对照

在固定临时路径交替执行 A、B、B、A 两轮。用 `entry.py` 调用 BASE overlap 和 SFT 轨迹测试中的真实入口，CPU、FP32、SDPA、关闭编译。用只读探针记录 MuonAdamW 更新前完整梯度和更新差。比较时每个张量要求 dtype 相同且 `torch.equal`，结构、标量和字段名也要求一致。早期使用不同临时路径导致数据元信息不同，改用同一路径重新生成，未屏蔽字段。

| 阶段与步 | Loss 总和 / 有效目标 | 平均 Loss | 梯度 L2 | 参数差 L2 |
|---|---|---:|---:|---:|
| BASE 1 | 78.09259415 / 14 | 5.57804244 | 4.67259595 | 0.12317654 |
| BASE 2 | 66.75238800 / 12 | 5.56269900 | 7.98447743 | 0.00428244 |
| SFT 1 | 150.65754700 / 27 | 5.57990915 | 1.58216733 | 0.79526705 |
| SFT 2 | 144.62184143 / 26 | 5.56237852 | 1.60769607 | 1.00852226 |

两侧逐步 Loss、梯度、参数差、模型权重、优化器状态和第 2 步保存的 RNG 均完全相等。重载后以提示 `[1,2,3]`、温度 0 生成，BASE 得到 `[100,256]`，SFT 得到 `[219,17]`。SFT 同时验证连续训练与进程恢复。长测另比较了 16 次 BASE 和 8 次 SFT，各阶段所有 120 步的损失总和、有效目标、记录的学习率信息，以及第 120 步权重、优化器和 RNG 均逐项相等。

在 CUDA 上另行执行 `TORCH_COMPILE_DISABLE=1 python paired/gpu.py`。固定种子 42，GPT 两层、宽 128、双头、B=2、T=32、SDPA，裁剪上限 0.01。表内各列按步排列，显示值四舍五入。编译路径另由 `test_compiled_gpt_training` 覆盖。

| 精度 | Loss | 梯度 L2 | 参数差 L2 |
|---|---|---|---|
| FP32 | 5.544423 / 5.461830 / 5.379096 | 1.410958 / 1.410330 / 1.409757 | 0.258779 / 0.240365 / 0.238198 |
| BF16 | 5.544428 / 5.461972 / 5.379382 | 1.410795 / 1.410948 / 1.410692 | 0.279495 / 0.254692 / 0.248136 |
| FP16 | 5.544422 / 5.461840 / 5.379100 | 1.410974 / 1.410163 / 1.409656 | 0.258782 / 0.240362 / 0.238187 |

每种精度分别与自身基准相比。三步梯度及参数差完整张量、Loss、末步模型与优化器状态、CUDA RNG 和生成结果均相等，生成序列为 `[4,5,6]`。额外注入 FP16 溢出后两侧损失缩放同从 1024 降到 512。

## 性能对照与限制

### 真实入口的小模型计时

两步探针开启性能分析和张量拷贝。BASE 两步累计中位数 79.69 → 88.77 ms，有效目标每秒 326.82 → 293.14，下降 10.31%。SFT 为 34.19 → 26.51 ms、1,552.55 → 2,000.53，上升 28.85%。短测含启动开销，追加未挂钩的长测复核。

长测使用单线程 CPU、FP32、SDPA、相同微型数据、固定 CPU 亲和性和训练入口。分别运行 `taskset -c 6 python steady.py` 与 `taskset -c 6 python steady2.py`。每批 A B B A 顺序两轮，每次 120 步，去掉前 20 步后按事件统计 100 步，逐次计算再取中位数。第一批 BASE 已完成，SFT 拒绝了探针使用的负数保存间隔。第二批改用 SFT 合法参数 0 后跑完两个阶段。保留两批全部已完成样本，未修改项目默认值。

| 指标 | A | B | 变化 |
|---|---:|---:|---:|
| BASE 100 步累计秒 | 1.0730 | 0.9142 | −14.80% |
| BASE 有效目标每秒 | 1,049.34 | 1,230.61 | +17.27% |
| BASE 名义位置每秒 | 1,492.39 | 1,750.19 | +17.27% |
| BASE 整个进程秒 | 4.9584 | 4.6431 | −6.36% |
| SFT 100 步累计秒 | 0.7674 | 0.7231 | −5.78% |
| SFT 有效目标每秒 | 3,443.58 | 3,647.60 | +5.92% |
| SFT 名义位置每秒 | 8,357.58 | 8,852.73 | +5.92% |
| SFT 整个进程秒 | 4.5728 | 4.5949 | +0.48% |

BASE 第一批 100 步累计中位数 1.0269 → 1.2099 秒，第二批 1.0730 → 0.8845 秒。变化方向相反。B 单次用时范围 0.8541–1.9092 秒。同期有其他测试和训练负载，不能据此认定训练提速或排除小幅回退。CPU 实验不产生 GPU 训练显存指标。

### GDN 投影

`python ab.py` 在同一 CUDA 进程比较 `GatedDeltaNet.project_inputs`，Qwen4、BF16、B=2、T=256、宽 256、4 头。两侧热身各 10 次，按 ABBA 执行 5 轮，每块 100 次前反向。四个投影输出的平方均值之和均为 2.5897221565，梯度 L2 为 1.677605033，目标和有效梯度逐元素相等。该微基准在 R7 导入修复前运行，A/B 两侧相关投影源码均未再变动。

| 中位数 | 清理前 | 清理后 | 变化 |
|---|---:|---:|---:|
| CUDA Event 每次毫秒 | 3.252052 | 3.252467 | +0.013% |
| 原始位置每秒 | 157,493.38 | 157,467.35 | −0.017% |
| 峰值已分配显存，字节 | 42,949,632 | 42,949,632 | 0% |
| 每 100 次墙钟秒 | 0.317893 | 0.318659 | +0.24% |
| CPU 进程时间占墙钟 | 102.15% | 102.33% | +0.18 个百分点 |

投影每次时间范围约 2.94–4.52 ms。显存为两份模块同驻时的进程峰值。该负载无监督标签，位置吞吐量不能解释为训练有效目标吞吐量。分版本 GPU 利用率、完整 GPU 训练峰值与生产规模吞吐量均未测定。此次确定消除了分组路径一次被覆盖的计算，未证明端到端性能收益。

## 最终状态

**PASS WITH LIMITATIONS**。本地 [证据包](dev-ignore/cleanup-da6e4de/evidence.zip) 提供用例明细、对应清单、临时探针及数据。未验证项和风险见 [剩余技术债](REMAINING_TECH_DEBT.md)。
