# Nanochat 自动验证与晚间验收

**本轮只开发，所有运行项为 NOT VERIFIED，正式放行为 BLOCKED。** 用户明确取消了附件中的短测安排。本次执行测试数为 0，未运行静态检查、pytest、硬件预检、数据生成、训练、推理、评分或 dry-run。没有实测损失、梯度、更新量、恢复、吞吐或显存数据。以下命令均为后续执行说明。

## 基线与范围

修改前记录为 `main` 的 `ce3656fa8eedbbd4c56006c91279eadbd35d64ea`，本地 `origin/main` 同一提交。当前工作区已有模型、条件控制、BASE/MID/SFT、中文数据与评测、分布式代码、测试及大量实验产物的未提交变更。仅在独立文件名下新增验证代码，沿用当前工作区，以便读取正在开发的接口。未切换分支，未提交，未改训练默认值、模型、既有答案、历史用例或检查点。

现有仓库用 pytest、分散的 CLI、RunRecorder、checkpoint_manager、Engine 和多套评分器收集证据。此次目标是统一调度、固定输入、明确分母和保存异常。没有运行证据可归因生产缺陷。重点防范接口漂移、只看 loss、样本缺失、评分泄漏、后端回退、设备混用、截断和恢复时读到旧状态。

| 新增文件 | 调用链与用途 |
|---|---|
| `scripts/validation/{__init__,__main__,runner,worker,reports}.py` | 解析计划，按模块和种子隔离子进程，静态编译、pytest、超时、日志、报告、续跑与差异比较 |
| `scripts/validation/{preflight,generation}.py` | 分片、硬件、依赖和 checkpoint_manager 预检，绑定精确权重、tokenizer、精度、Engine 与 collect_generation |
| `scripts/validation/{model,model_attention,model_inference}.py` | GPT、FP64 参考、真实梯度、参数更新、采样、KV 与内核轨迹，详见[模型矩阵](../../实验报告/模型与能力验证/validation_model.md) |
| `scripts/validation/{training,training_worker,training_evidence,stability}.py` | BASE 逐位重放、故障注入、阶段 CLI、training_cycle 晋级证据与 BASE 日志，详见[生命周期矩阵](../../实验报告/模型与能力验证/validation_training.md) |
| `scripts/validation/{capability,capability_bank,capability_scoring,acceptance}.py` | A–J 诊断、独立配对泛化、盲答、匿名评审与正式留出集，详见[评分协议](../../实验报告/模型与能力验证/validation_capability.md) |
| `scripts/validation/context.py` | 原生训练可行性、实际权重的六项独立状态和逐题记录 |
| `configs/validation/{profiles,experiments}.json` | CPU 和三种 GPU、L0–L6、九类历史用例、11 组对照条件 |
| `tests/test_validation_{runner,model,training,stability,capability,context}.py` | 调度、评分器、训练记录、模型、故障与边界用例 |
| `docs/validation{,_model,_training,_capability}.md` | 交付、执行计划、能力覆盖与限制 |

## 晚间执行顺序

在 WSL Linux 已安装项目依赖的环境使用 Bash。项目声明 Python ≥3.10、PyTorch 2.9.1 和 pytest ≥8。命令不会自动安装依赖。以下各块沿用第一块设置，按需要分开运行。输出目录必须全新，未传 `--output` 时自动分配。只有 `--resume` 可续用本入口生成的目录。

```bash
cd /mnt/d/nanochat
V=(python -m scripts.validation)
OUT="$PWD/outputs/validation/$(date -u +%Y%m%dT%H%M%SZ)-$$"
GPU=4060ti
"${V[@]}"
"${V[@]}" --level 0,1,2 --profile cpu --seed 42 --dry-run
"${V[@]}" --level 0,1,2 --profile cpu --seed 42 --timeout 1800 --continue-on-error --output "$OUT/short"
"${V[@]}" --module resume --profile cpu --seed 42 --timeout 1800 --output "$OUT/replay"
"${V[@]}" --module lifecycle --stages all --profile cpu --timeout 3600 --output "$OUT/stages"
"${V[@]}" --module history --profile cpu --timeout 7200 --continue-on-error --output "$OUT/history"
"${V[@]}" --module regression --profile cpu --timeout 21600 --continue-on-error --output "$OUT/regression"
```

无选择时仅列配置。`--level` 与 `--module` 可以合并或重复，按首次出现去重。L0 静态编译源码并解析配置，L1 自动发现 `tests/test_validation_*.py`，L2 检查微型架构、数值与推理，L3 包括 resume、lifecycle、history。regression 对 `tests`、`data/tests`、`experiments` 全量调用 pytest，不筛掉 slow 标记。存量用例自带尺寸和跳过条件。history 只跑配置中选出的九类定向回归。CPU 运行会隐藏 CUDA。

默认在 FAIL 或 BLOCKED 后停止，`--continue-on-error` 允许收集后续模块和 pytest 失败。SKIP、PARTIAL、NOT VERIFIED 和 PENDING INTEGRATION 均不能获得整体通过。除列计划和 dry-run 外，仅整体 PASS 返回 0。脚本中使用 `set -e` 时请注意这一点。

### 硬件与正式模型前检查

| `--profile` | 目标 | 默认精度 | 默认 PyTorch 分配器上限 |
|---|---|---|---|
| cpu | 本机 CPU | FP32 | 不适用 |
| 4060ti | RTX 4060 Ti 16 GiB | BF16 | 14 GiB |
| 3090 | RTX 3090 24 GiB | BF16 | 22 GiB |
| a800 | A800 80 GiB | BF16 | 76 GiB |

以上是配置预算，实际 GPU、驱动、CUDA、可用磁盘、依赖和可行长度均未探测。用 `CUDA_VISIBLE_DEVICES` 选一张卡。启动器在可见设备 0 上检查型号、总量、空闲量和精度，`--vram-gib` 可调整。限额只约束接入的进程内 PyTorch 分配器，不能约束其他应用、驱动、NCCL、第三方原生分配或所有 pytest 外部子进程。`--disk-gib` 是要求保留的可用空间，`--estimate-seconds` 需来自同配置估算，`--timeout` 是每模块每种子的墙钟秒数。示例预算需结合实际磁盘、检查点代数和速度调整。

以下变量由本地实际文件决定，命令缺值会在 Bash 或预检阶段报错。`DATASET` 采用 BASE 的 train/val Parquet 布局，`TOKENIZER` 是 tokenizer.json 所在目录，`MODEL` 指向精确的 model_XXXXXX.pt，`TRAIN_JSONL` 是可审计的训练样本清单，`RUN_DIR` 指向 training_cycle 的 plan.json 所在目录。`ESTIMATE_SECONDS` 是预计用时秒数。检查点需要同目录元数据与绑定的 tokenizers 快照。检查分片 schema、非空行数与整文件重复不涵盖所有行级泄漏。

```bash
"${V[@]}" --module preflight --profile "$GPU" --formal --dataset "${DATASET:?}" \
  --tokenizer "${TOKENIZER:?}" --checkpoint "${MODEL:?}" --disk-gib 20 \
  --estimate-seconds "${ESTIMATE_SECONDS:?}" --timeout 43200 --output "$OUT/preflight"
"${V[@]}" --module lifecycle --formal --evidence "${RUN_DIR:?}" --timeout 7200 --output "$OUT/cycle"
"${V[@]}" --level 2 --module resume --formal --profile "$GPU" --seeds 42,43,44 \
  --timeout 3600 --continue-on-error --output "$OUT/gpu"
```

全新 BASE 训练无需初始权重，可从预检命令移除 `--checkpoint`。正式预检不会启动训练。多种子每个模块独立执行，保留每个种子的失败，只有所有种子具备同名数值字段时才汇总。

### L4 专项、性能和长上下文

```bash
"${V[@]}" --module capability --profile "$GPU" --checkpoint "${MODEL:?}" --train-data "${TRAIN_JSONL:?}" \
  --seeds 42,43,44 --max-new-tokens 128 --timeout 10800 --continue-on-error --output "$OUT/capability"
"${V[@]}" --module attention --profile "$GPU" --formal --backends auto,math,flash,efficient,cudnn,fa2,fa2-torch,fa3,native-auto \
  --lengths 64,128,256 --warmup 10 --steps 50 --repeats 3 --timeout 7200 --output "$OUT/attention"
"${V[@]}" --module context --formal --profile "$GPU" --checkpoint "${MODEL:?}" \
  --contexts all --context-repeats 2 --timeout 43200 --dry-run
"${V[@]}" --module context --formal --profile "$GPU" --checkpoint "${MODEL:?}" \
  --contexts 2k,4k --context-repeats 2 --timeout 14400 --continue-on-error --output "$OUT/context"
```

长上下文默认只做计算、推理和理解检查。按 2K、4K、8K、12K、32K、64K、128K、256K、512K、1M 分档，K 和 M 分别为 1024 和 1048576。先看短档的结果和显存，再选择更长档位。`--contexts all` 只表示请求完整列表。CPU 探针限制在 4096。长序列可能因 RoPE、窗口、KV、模型配置、显存或内核被拒绝，程序不会缩短输入冒充成功。

`contexts.json` 六列分别对应候选策略可构造、绑定权重可加载、完整前向有限、真实反向和更新、Engine 推理完成、封闭问答正确。另记 KV 全量与增量 logits、贪心分歧、旋转位置、显存及短题前后变化。每题实际输入加预留输出精确等于档位预算。用相同事实移动关键文档，覆盖单针、多针、跨段绑定、事实更新、多文档多跳和结构化摘要。按位置至少 8 个回答且所有闭式题正确才标理解 PASS。缺少更新证据的完整六项结论至多 PARTIAL。短题复测只检查一个固定控制项，开放摘要能力仍需人工评估。结果不会写回模型上下文策略。

以下两条会各自执行**真实单步更新**。前者复用原生微型合成模型。后者每档重新加载权重，只在内存中用合成序列更新一次，受训练上下文约束，不保存模型或发布检查点。

```bash
"${V[@]}" --module native-context --profile cpu --contexts 64,128,256 --output "$OUT/native"
"${V[@]}" --module context --formal --context-update --profile "$GPU" --checkpoint "${MODEL:?}" \
  --contexts 2k --context-repeats 2 --timeout 14400 --output "$OUT/context-update"
```

### L5 稳定性、异常停止与恢复

默认没有训练行为。读取 BASE 的单次 `run_records/<run_id>/<attempt_id>/events.jsonl` 时，需带同目录 manifest.json。`--train-steps` 使用原计划总步数。检查事件连贯性、身份、正监督数、损失归一化、学习率、已记录的梯度和更新样本、最终检查点事件与 BPB。仅含恢复后半段、缺少终点或采样证据时至多 PARTIAL。离线日志不能证明模型文件仍完好。CPU 的每步时间与 CUDA Event 耗时单独统计。

```bash
"${V[@]}" --level 5 --events "${EVENTS:?}" --train-steps "${TOTAL_STEPS:?}" --output "$OUT/stability"
```

**下方命令会启动新的单卡 BASE 稳定性训练。** 仅在明确选择这项实验时执行。它使用独立的 2 层 MHA、长度 256、每步两个微批、1000 步计划。规模可通过 `--depth`、`--train-length`、`--train-steps` 改变。这属于稳定性实验，正式目标配方应另用其原始 launcher，并向只读入口提供日志。

```bash
SOAK=(--module stability --formal --start-training --profile "$GPU" --dataset "${DATASET:?}" \
      --tokenizer "${TOKENIZER:?}" --train-steps 1000 --save-every 100 --train-length 256 \
      --depth 2 --disk-gib 20 --estimate-seconds "${ESTIMATE_SECONDS:?}" --timeout 43200)
"${V[@]}" "${SOAK[@]}" --output "$OUT/soak"
```

若给出 `--max-loss`，超过该每目标自然对数损失阈值会请求停止。异常更新样本或磁盘水位不足也会向 BASE 发 SIGTERM，争取在下个安全边界保存。超时会先向进程组发 SIGTERM，最多等待 45 秒再强制终止。进程异常退出、磁盘耗尽或强杀均可能无法保存最新一步。旧目录保留。

下方是**中断后的替代命令**。`PREVIOUS_ATTEMPT` 指向已有 `stability-contract.json` 的具体子目录。自动选择最新完整可续训步骤，记录拒绝原因，核对训练契约与数据，复制选中的单 Rank 文件并复核，随后在新目录继续。恢复不会自动重试触发异常的配方。

```bash
"${V[@]}" "${SOAK[@]}" --recover "${PREVIOUS_ATTEMPT:?}" --output "$OUT/recovered"
```

### L6 正式留出集与报告

`SUITE` 是既有中文课程 test 或 ood JSONL，`SUITE_SHA` 使用独立发布清单的固定值。只读加载，不改答案。真实模型使用自身历史，工具题只接入仓库本地受限交互环境。每个普通对话轮次各计一次，工具会话整体计一次。未完成的人评、跨版本报告、缺失前置证据与不一致的模型身份不能放行。前置报告按模块和种子唯一选择，避免从多次结果中挑最好的一份。以下命令只消费已经存在的报告。

```bash
"${V[@]}" --level 0,1 --output "$OUT/checks" --timeout 1800 --continue-on-error
"${V[@]}" --level 6 --formal --profile "$GPU" --checkpoint "${MODEL:?}" \
  --suite "${SUITE:?}" --suite-sha256 "${SUITE_SHA:?}" --train-data "${TRAIN_JSONL:?}" \
  --reports "$OUT"/{checks,gpu,history,cycle,attention,capability,context-update,stability}/report.json \
  --timeout 43200 --output "$OUT/final"
"${V[@]}" --summary --reports "$OUT"/*/report.json --output "$OUT/summary"
```

示例使用 checks 提供 L0 和 L1，gpu 提供 L2 与恢复证据。只读日志目录 stability 可换成本轮启动并完成的 soak。各报告必须来自同一源码快照，且包含当前种子。缺少报告时可只传已有路径，缺项会记录为 NOT VERIFIED。

### 续跑、历史比较与报告解释

```bash
"${V[@]}" --level 0,1,2 --profile cpu --seed 42 --timeout 1800 --continue-on-error \
  --output "$OUT/short" --resume
"${V[@]}" --level 0,1,2 --profile cpu --seed 42 --timeout 1800 --continue-on-error \
  --compare "${PREVIOUS_REPORT:?}" --output "$OUT/compare"
```

- `--resume` 续跑验证计划，逐项保留匹配的 PASS，其他项写入新尝试目录。按源文件字节、依赖、配置、输入及种子绑定，恢复时复核结果摘要。代码或输入变化请启用新输出目录。它不会接续训练步，训练步恢复使用 `--recover`。
- `report.json` 是带摘要的主报告，另有 `summary.md`、`results.csv`、`failures.jsonl`。每次尝试含请求、worker.log、成功返回的 result.json 以及专项产物。pytest 另有 junit.xml。超时或崩溃时以主管报告和日志为准。根目录 failures.jsonl 包含所有未通过项，能力模块另存逐例错误。比较只在协议标识相同时计算数值差，协议不同仍展示状态变化。
- 资源统计包括墙钟、进程 CPU 时间、进程树抽样 RSS 和已接入分配器峰值。短命子进程可能漏采，共享页可能重复计入 RSS。后端微基准独立给出均值、中位数、总体标准差、CV、P95、设备计时及两种吞吐。GPU 训练的权重散列、诊断采样会扰动速度，不能用作无观测开销的性能基线。
- 离线策略默认开启，继承仓库与 Hugging Face 的本地缓存开关。没有付费 API、教师推理、云端启动或常驻调度。外部答案的输入、匿名评审及差异分析见[能力协议](../../实验报告/模型与能力验证/validation_capability.md)。

## 风险、待集成和验收状态

| 永久回归风险 | 后续证据入口 | 本轮 |
|---|---|---|
| CUDA Stream、预取与 Graph 生命周期 | history 的 cuda 分组、目标卡专项 | NOT VERIFIED |
| 浮点稳定与梯度溢出 | numerics、FP64 参考、history 的 numeric | NOT VERIFIED |
| 训练、空监督和真实更新 | architecture、resume、lifecycle、stability | NOT VERIFIED |
| 采样与上下文边界 | inference、context、sampling | NOT VERIFIED |
| KV、连续批处理与后端回退 | inference、attention、cache | NOT VERIFIED |
| 检查点发布、损坏和恢复 | resume、checkpoint | NOT VERIFIED |
| 数据、分词与泄漏 | preflight、capability、acceptance、data | NOT VERIFIED |
| 分布式与优化器 | history 的 distributed 和独立多卡验收 | NOT VERIFIED |
| 性能退化、真实显存与实验条件 | attention、stability、performance、历史比较 | NOT VERIFIED |

- **PENDING INTEGRATION** 包括 Engine 重复惩罚、Indexer 完整优化器续训、各阶段缺失的动态梯度与恢复证据。正式中文评测依赖并行开发中的 `eval.zh_generation`、`eval.zh_scoring`，条件控制依赖对应模型接口。未合入或发生变更时需保留报错和对应测试。
- 正式生命周期只读证据目前至多 PARTIAL，开放题需独立人评。因此即使工程检查全部满足，综合验收仍可能保持 BLOCKED。未建立自动替代人工裁定、外部服务调用、任意生成代码执行或多卡 NCCL 结论。
- 已确认新生产 Bug 为 0 项，含义是没有运行复现证据。没有据此宣布修复、训练可用或能力提升。发现问题后按仓库规范记录级别、文件、函数、复现命令、真实输出、根因与建议，由所属窗口处理。
