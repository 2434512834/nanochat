# nanochat 本机单卡训练验收

验收目标是本地 `main` 工作树，基线提交为 `06b93ed33c0e4d2a11654144832b396e9f0754dc`。验收包含未提交改动和相关新增文件。Python、测试和训练均在 Ubuntu WSL 执行。未升级驱动、CUDA 或 PyTorch。两次本地历史读取触发 Git 对缺失对象的自动取回，均在 DNS 解析阶段失败。后续关闭惰性取回，验收未使用任何远端 Git 对象。

本机实际环境为 RTX 4060 Ti 16 GB、PyTorch 2.9.1+cu128、Python 3.10.20 和驱动 621.47。历史正式 Run3 冻结为 RTX 3090 24 GB、PyTorch 2.4.0+cu121、BF16 SDPA eager 和指定的 16,384 词表快照。本机证据的结论适用于实际运行的配置。

本轮证据在 [wsl-local-20261229T133732Z](../outputs/final-single-gpu-acceptance/wsl-local-20261229T133732Z/) 目录。该目录保存源码和产物哈希、工作树补丁、原始退出码、JUnit、逐步轨迹和 41 项验收明细。大文件和模型权重留在独立 Linux 工作目录，证据记录路径和哈希。

## 已复核的关键结果

- 全量 LCCC 从 6,850,506 条原始记录得到 6,722,248 条准入记录。71 个 Parquet shard 核验通过，Train、Val、Test 分别是 6,692,291、19,986、9,971。独立扫描未发现跨 split 重复或坏行。
- 43M BASE 本机 CUDA BF16 连续 100 步，与第 50 步真实退出后恢复至 100 步的权重、优化器、RNG、LR、OBFD v3、游标和后续批次逐位一致。子进程实际退出码为 `0 / 75 / 0`。连续组第 100 次实际更新的 LR 倍率为 `0.05`。
- 连续组实际累计 398,811 个监督目标。逐步原始 loss 从 9.70450007 降到 6.01500952，名义输入 409,600 个位置。
- 同一独立加载的第 100 步 checkpoint 在本机 **切片**的整个 Val 和 Test 上遍历耗尽。Val 为 512 文档、17,975 个监督目标、BPB 2.7062991761。Test 为 512 文档、18,188 个监督目标、BPB 2.7051917283。
- 本机候选 16,384 词表 SHA256 为 `f5d85fd47d6ea1f3881b765cbb7b866fa6ceebc4caabe928c873df99c3cb459d`。冻结历史 SHA256 为 `1cc33265e9b2c944cb4ad2e32e868fb6d58c098e71a37e742e2db8a0da86b7d6`，在工作区核验 164 份快照，匹配数为零。正式 Run3 和其 1,000 步 checkpoint 的完整评估依赖该身份。
- 真实中文对照的五组往返成功率都是 100%。8K 默认 BPE 和 Jieba v2 的实际词表都是 8,192。三个请求 32,768 的实验实际分别为 21,050、13,391、3,165，均记录为未达目标词表。已核对 Jieba 0.42.1、regex 2025.9.1 和词典 SHA256。
- 实际 LCCC 切片的 OBFD 无缓存、冷缓存、热缓存和独立进程恢复给出完全相同的输入、目标、文档 ID、装箱引用及监督计数。
- 本机 FIFO 与 OBFD 都完成 24 次真实 CUDA 更新。剔除前 8 步后，FIFO 为 52,766 个监督目标/秒，OBFD 为 57,084 个监督目标/秒。在这 24 步，Padding 分别是 39 和 102 个位置。配对保持模型配置、模型种子和数据种子一致，运行未另存初始权重。吞吐只表示这次固定切片的测量。
- CUDA LM-head 梯度对量化输入 FP32 参考的相对 L2 为 `dx=0.0016697587`、`dw=0.0000011089`，比较中 NaN 和 Inf 均为零。另在原容差下修复了 compact QSA 的 BF16 梯度累加问题。
- LM-head 的 `dw` 超过预设的 `1e-6` 上限。用 FP64 重算参考、关闭 BF16 降精度归约后仍未达标。原生 SDPA 的实际 Flash、Efficient 和 Math 路径总计 465,920 个逐元素比较，484 个超出原容差。相同输入的强制 Math 对照超差为零。这里的训练损失保持有限，数值验收仍失败。
- 真实 LCCC 的 CUDA BFD SFT 完成 100 次有效更新，累计 172,685 个助手监督目标。第 50 步真实 SIGTERM 后另进程恢复，末步 Validation BPB 2.7150，最低 2.6992。第三个独立 CUDA 进程从第 100 步生成。三进程退出皆为 0。首次启动的两项 Base 专用参数被 SFT CLI 拒绝，原始失败与移除参数后的回放均已保留。
- Gutenberg 实际 8,192 上下文 CPU 工程回放中，三次训练与 1+2 恢复逐位一致，训练覆盖 24,576 个真实唯一目标。短检索固定三例过拟合后为 3/3，独立三例为 0/3、独立扩展为 0/30。移除目标后仍输出记忆答案。该 checkpoint 在 128 Token 未达到长度泛化前置门槛。
- CUDA 8,192、32,768、131,072、524,288 逐级通过训练和恢复。80,348 参数 GDN 的 1,048,576 长度完成三次更新，与 1+2 独立恢复逐位一致。每步监督数为 1,048,576、1,048,576、35,865，合计遍历 Train 唯一目标 2,133,017 个，重复为零。PyTorch CUDA 分配峰值为 22,150 MiB，保留峰值为 25,270 MiB。本机标称专用显存是 16 GB，两者是不同测量口径。
- 独立追加四步计划与 1+3 恢复也逐位一致。第四步实际有效目标为 1,048,576，来自自然进入第二个 epoch 的重读。四步共 3,181,593 个有效目标，其中重复 1,048,576，唯一目标仍为 2,133,017。该结论覆盖主机 WSL 上的小型 GDN，不具备把资源估计外推到 43M Dense 的条件。
- 实际 Gutenberg 百万 Token 的缓存测得两个完整连续段，各 1,048,576 个真实有效目标。第三段保留文档尾部 35,865 个目标。冷缓存编码一次，热缓存及独立恢复重复编码零次，所有对照批及游标一致。

## 修复

- 阶段调度及证据验证覆盖失败传播、真实中断、损坏 JSON 和 checkpoint、阶段依赖、源码和输入漂移，验证过的阶段可从同一工作目录续跑。
- 显式 PyTorch 2.4 适配策略验证兼容层加载及子进程继承。矩阵乘法、预加载 hook 和 GQA 保留实际计算或拒绝不支持的操作。43M 比较器拒绝缺字段、dtype 或 shape 不同、非有限值，并分别报告逐位一致、浮点容差、离散状态和进程退出。
- BASE 缓存验收明确走 `obfd_window_v1` 及 loader state v3。完整评估绑定 checkpoint、Tokenizer 和冻结 split 清单，确认数据耗尽后原子发布。
- 正式 Gutenberg 训练验收使用 BASE 入口、OBFD、文档偏移、独立进程恢复和缓存身份。P8 检索按参数选择模型和 checkpoint，短距离设固定例、独立例、干扰、换键换值及移除目标的控制组。
- compact QSA 在 FP32 下累加被多个选中索引引用的 K/V 梯度，再在张量边界转换回原精度。
- Qwen4 标准 GDN 布局只初始化实际分配的参数。DSA 短序列蒸馏将对优化器可见的 selector 导数保留为数学零，并覆盖带此选项的分进程恢复轨迹。
- 恢复 DSA 超过 4,096 Token 时的分块反向重算。分块 MTP 在每块重建文档隔离掩码并走独立 SDPA，四步梯度轨迹和掩码重算断言保持原标准。
- 增加独立子进程的缓存恢复用例，验证硬退出前已提交与尚未刷盘的记录、两个后继写入进程及 SQLite 完整性。
- 迁移调用已退役接口的本地夹具，修复默认单卡 Ampere 启动选项和参数量审计，保留配置错误、哈希污染和非法父权重的拒绝断言。

## 回归闭环

| 回归 | 收集 | 选中 | 通过 | 失败 | 跳过 | 明确排除 |
|---|---:|---:|---:|---:|---:|---:|
| 首轮四组 CPU | 6,916 | 6,897 | 6,144 | 114 | 639 | 19 |
| 修复后四组 CPU | 6,920 | 6,879 | 6,230 | 10 | 639 | 41 |
| 单 CUDA 补充 | 6,929 | 626 | 559 | 3 | 64 | 见选择清单 |

CUDA 补充由首轮 CPU 的硬件条件跳过项和 CUDA 可见时新增收集的节点组成。626 个选中节点均被 JUnit 记录。CPU 和 CUDA 统计各用自己的分母。三个 CUDA 失败是连续 MHA、连续 GQA 和打包 MHA 的原生 BF16 精度断言。

10 个 CPU 失败仍受旧研究档案的配方解析影响。已用本机对象恢复五份档案到各自的原始 SHA256，同时保存修复前字节。原解析器与若干历史源码对象在本机缺失，当前配置验证保持严格。历史云端另有 301 项失败的摘要，本机找不到其原始 nodeid 与异常栈。本机单独的一轮历史 Linux 126 项已按原日志分类，未纳入当前通过数。

本机真实数据的阶段闭环是 BASE 100 步、Gutenberg CPT 12 步、项目代码 FIM 12 步、LCCC SFT 8 步，以及独立生成。Context Extension、MID、Cold Start、KD、Conditional KD、RLVR、DPO、联合策略和训练循环还具备定向工程证据。正式数据和模型质量判定见训练路线矩阵。

## 精确复测入口

以下命令在 Ubuntu WSL 内从项目根目录执行。每次新跑使用空的工作目录。复用同一目录时加 `--resume`。

```bash
p="$PWD/.venv/bin/python"
e="$PWD/outputs/final-single-gpu-acceptance/wsl-local-20261229T133732Z"
sample=$(cat "$e/lccc_sample_dir.txt")
tok="$PWD/outputs/lccc-base-acceptance/02_tokenizer/candidate_16k"

python -m scripts.final_single_gpu_acceptance --python "$p" \
  --work "$HOME/nanochat-final-recheck" --qualification functional \
  --device cuda --expected-gpu 'RTX 4060 Ti' \
  --dataset "$sample" --tokenizer "$tok" --stage environment --stage collect

NANOCHAT_OFFLINE=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled OMP_NUM_THREADS=1 \
  "$p" -m scripts.accept_lccc_resume_43m --dataset-path "$sample" \
  --tokenizer-dir "$tok" --work "$HOME/nanochat-recheck-resume43" \
  --device cuda --compute-dtype bfloat16 --compat off --steps 100 --interrupt-step 50

"$p" -m pytest -q tests/test_final_single_gpu_acceptance.py \
  tests/test_accept_lccc_resume_contract.py tests/test_cloud_torch24_compat.py \
  tests/test_eval_base_split.py tests/test_bench_data_context.py

"$p" -m pytest --collect-only -q

python -m scripts.final_single_gpu_acceptance --python "$p" \
  --work "$(mktemp -d)" --qualification functional --device cpu \
  --excluded-tests "$e/excluded_tests.json" --stage collect --stage regression

python -m scripts.final_single_gpu_acceptance --python "$p" \
  --work "$(mktemp -d)" --qualification functional --device cuda \
  --stage environment --stage numerics --stage numerics-backends --continue-on-failure
```

全量 LCCC 转换写入新的 Linux 目录，配置以数据所在父目录解析相对路径。

```bash
data_work=$(mktemp -d)
"$p" -m data.cli convert --config configs/data/datasets.example.yaml \
  --dataset-path data-local/raw --output-dir "$data_work" \
  --preserve-turns --session-isolation
"$p" -m data.cli verify --dataset-dir "$data_work/lccc_base" --reject-cross-split \
  --identity-not-applicable source_document_id

gutenberg=$(cat "$e/gutenberg-work-dir.txt")
long_work=$(mktemp -d)
"$p" -m scripts.accept_real_long_context --data "$gutenberg" \
  --tokenizer "$gutenberg/tokenizer" --work "$long_work" \
  --length 1048576 --steps 3 --compare-resume --device cuda --compute-dtype bfloat16

long_archive=$(cat "$e/long-gpu/work-dir.txt")
"$p" -m scripts.bench_data_context 128 512 2048 8192 32768 131072 524288 1048576 \
  --checkpoint-dir "$long_archive/1048576/full/base_checkpoints/long-context" \
  --checkpoint-step 3 --background-parquet "$gutenberg/train/gutenberg-100.parquet" \
  --held-out-parquet "$gutenberg/val/gutenberg-10.parquet" --device cuda \
  --compute-dtype bfloat16 --samples 30 --memorize-work "$(mktemp -d)/retrieval"

"$p" -m scripts.bench_bf16_gradient_reference --device cuda \
  --output "$(mktemp -d)/bf16_lm_head.json"
"$p" -m pytest -q tests/test_cuda_sdpa_reference.py
```

正式配置和阶段顺序见 `acceptance_plan.json`。历史 3090 环境和精确快照具备时，先用 `python -m scripts.final_single_gpu_acceptance --help` 核对入口，按证据中冻结的身份和前置门禁复测。`run3_metrics.jsonl` 为零行，`run3_training_config.json` 记录未启动的门禁原因。

<!-- final-acceptance-results -->

## 最终状态统计

| 状态 | 数量 |
|---|---:|
| PASS | 22 |
| FAIL | 4 |
| PARTIAL | 13 |
| BLOCKED | 1 |
| NOT_RUN | 0 |
| OUT_OF_SCOPE | 1 |

## 六类准入结论

| 项目 | 状态 | 实测依据 |
|---|---|---|
| 历史环境 BASE 核心工程 | BLOCKED | 正式 Run3、冻结 tokenizer 与历史环境未具备，本机功能证明已归档 |
| 完整单卡训练功能 | FAIL | 当前收集 6920，明确排除 41，CPU {'passed': 6230, 'skipped': 639, 'failure': 10}，CUDA 补测 {'passed': 559, 'skipped': 64, 'failure': 3} |
| 百万 Token 工程 | PASS | 真正 GPU 三步的有效目标 [1048576, 1048576, 35865]，追加计划 [1048576, 1048576, 35865, 1048576]，三步对 1+2 逐位一致 True |
| 百万 Token 检索 | FAIL | 固定过拟合和 384 步短课程均为固定 3/3、独立 0/3、独立扩展 0/30 |
| 模型质量 | PARTIAL | 本机损失下降和有限实际评估具备，正式质量与检索泛化未验收 |
| 暂缓的环境兼容性 | BLOCKED | 缺 3090/Torch 2.4 实机、FA2/FLA 等可选后端 |

正式 BASE、CPT、SFT 和更大规模预训练均等待完整准入。各阶段需要的上游、数据和质量条件见 [训练路线明细](../outputs/final-single-gpu-acceptance/wsl-local-20261229T133732Z/training_routes_matrix.json)。

## 41 项验收明细

| 编号 | 项目 | 状态 | 实测结果 |
|---|---|---|---|
| A01 | 当前 CUDA 环境 | PASS | 本机 RTX 4060 Ti 16 GB、Torch 2.9.1+cu128、CUDA 12.8，真实 CUDA BF16 更新 |
| A02 | 数据完整性 | PASS | 71 个全量 Parquet shard 核验通过，文件和数据身份已绑定 |
| A03 | 数据转换 | PASS | 6,850,506 条转为 6,722,248 条，128,258 条按规则排除，保留会话 |
| A04 | 数据集隔离 | PASS | Train 6,692,291、Val 19,986、Test 9,971，独立审计跨 split 重复 0、坏行 0 |
| A05 | Tokenizer | PARTIAL | 本机 16,384 词表与 43M 维度相符，164 份快照找不到冻结历史 SHA |
| A06 | 中文 Tokenizer | PASS | 真实中文 Train 语料分词对照，兼顾 BPE、Jieba v1/v2、Unicode Character、混合 UTF-8 和往返 |
| A07 | Tokenizer 持久化 | PASS | 保存重载、指纹绑定、不同快照拒绝、spawn 和 Jieba RLock 定向回归 |
| A08 | Token Cache | PASS | 真实 LCCC off/cold/hot/独立复原输入、目标、文档和计数等价 |
| A09 | 缓存失效与恢复 | PASS | 脏行载荷重建、数据/Tokenizer/预处理失效、真实进程退出与并发写入均验证 |
| A10 | BASE OBFD | PASS | 实际 OBFD v3 训练、有限装箱和精确恢复，FIFO/OBFD 各真实 24 步 |
| A11 | SFT BFD | PASS | 本机真实 LCCC BFD 100 步，累计 172,685 个有效目标，50 步真正退出后恢复，完成验证与独立生成 |
| A12 | DataLoader 恢复 | PASS | BASE 真实退出后预取和后续批次、OBFD 窗口、游标全量一致 |
| A13 | Forward | PASS | 43M CUDA BF16 MHA/SDPA 100 次有效前向，Val/Test 独立前向 |
| A14 | Backward | PASS | 实际反向更新和独立恢复一致，LM-head 对照无 NaN/Inf |
| A15 | Optimizer | PASS | 实际 MuonAdamW 权重改变，恢复优化器状态浮点误差 0 |
| A16 | LR Scheduler | PASS | 43M 与装箱对照末次实际 LR 0.05，恢复各组 LR 一致 |
| A17 | BASE 正式训练 1,000 步 | BLOCKED | 正式 Run3 未启动，无正式指标行 |
| A18 | Checkpoint | PASS | BASE 0/50/100 步权重、优化器、metadata 经哈希与独立加载核验 |
| A19 | 43M GPU 断点恢复 | PARTIAL | 本机 43,253,760 参数 CUDA 100 对 50+50 真退出逐位一致 |
| A20 | 完整 Validation | PARTIAL | 本机切片全量 Val 512 文档、17,975 监督目标、BPB 2.7062991761 |
| A21 | 完整 Test | PARTIAL | 本机切片全量 Test 512 文档、18,188 监督目标、BPB 2.7051917283 |
| A22 | 模型学习能力 | PARTIAL | 本机 43M 100 步逐步原始 loss 9.70450007 到 6.01500952，实际 398,811 监督目标 |
| A23 | BF16 数值正确性 | FAIL | LM-head 无非有限值、QSA CPU 原容差复测通过。CUDA SDPA/QSA {'failure': 3, 'passed': 20}，CUDA GDN/KDA {'passed': 17}，验收入口状态 1 |
| A24 | 当前可用后端正确性 | FAIL | LM-head 无非有限值、QSA CPU 原容差复测通过。CUDA SDPA/QSA {'failure': 3, 'passed': 20}，CUDA GDN/KDA {'passed': 17}，验收入口状态 1 |
| A25 | 百万 Token 数据路径 | PASS | 真实 Gutenberg 1M OBFD v3 最大 1,048,576 个连续有效目标，冷/热/无缓存和恢复一致 |
| A26 | 百万 Token 训练 | PASS | 真正 GPU 三步的有效目标 [1048576, 1048576, 35865]，追加计划 [1048576, 1048576, 35865, 1048576]，三步对 1+2 逐位一致 True |
| A27 | 百万 Token 恢复 | PASS | 真正 GPU 三步的有效目标 [1048576, 1048576, 35865]，追加计划 [1048576, 1048576, 35865, 1048576]，三步对 1+2 逐位一致 True |
| A28 | 百万 Token 检索 | FAIL | 固定过拟合和 384 步短课程均为固定 3/3、独立 0/3、独立扩展 0/30 |
| A29 | CPT、Context Extension、MID | PARTIAL | 真实 Gutenberg CPT 12 步，Context Extension 6 项定向用例通过，MID 覆盖工程测试 |
| A30 | FIM | PASS | 12 次实际代码 FIM 更新，真实父权重从 CPT 传入，FIM 定向 30 通过 |
| A31 | SFT | PARTIAL | 本机真实 LCCC BFD 100 步，累计 172,685 个有效目标，50 步真正退出后恢复，完成验证与独立生成 |
| A32 | Cold Start | PARTIAL | Cold Start 合成夹具真实更新、同 tokenizer 及父 ID 校验并发布 promoted.json |
| A33 | KD、Conditional KD | PARTIAL | 条件蒸馏 11 个工程用例通过，覆盖教师隔离、角色、跨词表梯度、阶段入口和目标 |
| A34 | RLVR | PARTIAL | 训练入口、掩码、验证奖励与更新有工程证据 |
| A35 | DPO | PARTIAL | 已测合成偏好对及参考策略，验证拒绝条件、梯度及 checkpoint 传递 |
| A36 | 模式融合 | PARTIAL | 合成 BASE MoE+MTP 续训和联合策略权重、控制器逐位恢复，另具 CAL 夹具 |
| A37 | 阶段间权重传递 | PASS | 真实 BASE 100→Gutenberg CPT 12→代码 FIM 12→LCCC SFT 8，末步由独立进程生成 |
| A38 | Evaluation、晋级、Training Cycle | PARTIAL | 独立耗尽本机切片、Training Cycle 工程测试、Cold Start 晋级夹具 |
| A39 | 单卡性能 | OUT_OF_SCOPE | 4060 Ti 正式性能按任务排除，真实同卡 FIFO/OBFD 吞吐和等待另报 |
| A40 | 单卡完整回归 | FAIL | 当前收集 6920，明确排除 41，CPU {'passed': 6230, 'skipped': 639, 'failure': 10}，CUDA 补测 {'passed': 559, 'skipped': 64, 'failure': 3} |
| A41 | 可复现性 | PASS | 真实退出、日志失败、损坏和漂移检测、阶段依赖和 verify-existing 复核 |

逐项判定标准、源版本、原始退出码、复测命令、证据路径及未解决事项见 [机器可读验收矩阵](../outputs/final-single-gpu-acceptance/wsl-local-20261229T133732Z/acceptance_summary.json)。
