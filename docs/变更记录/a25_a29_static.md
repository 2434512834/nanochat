# A25–A29 分布式静态开发记录

## 修改前基线与验收计划

2026-12-26，分支 main，HEAD 969605f505095606950f5ed4fa35be52d92606be，与本地 github/main 的提交差异为 0/0。核对时工作区有 126 个已修改条目、127 个未跟踪条目，含未完成实验及已有实现。本次不改已有的 reducer.py、base_train.py、optim.py、checkpoint_resume.py 等脏文件，不碰历史数据、模型和实验结果。WSL Linux，Python 3.12.3，pytest 8.4.2，安装 torch 2.9.1+cu128。只做单进程纯函数、CPU 数学参考、文件和静态入口校验，禁用 GPU。

已查阅 AGENTS.md、历史回归规范、调用链与模型绕过审计、非模型代码索引、测试报告、优化清单和 12 月 13 日实施与审计资料。旧报告中的多机和精度假设必须由当前代码复核。附件提供了 A25–A29 表格和静态验收边界，另链的完整任务书未随附件提供。

|任务|现有调用链与已确认缺口|目标文件和验收|
|---|---|---|
|A25|scripts.distributed_train → ParallelConfig.read → scripts.base_train → prepare/admit_workers/preflight/prepare_optimizer。运行时校验与设备库存绑定，现有验收脚本将实际通信。|nanochat/distributed/topology.py、runtime.py 与共用纯函数。保留运行时 guard、历史字段和内存公式，比较原公式与新计算。|
|A26|GPTConfig → GPT → attention_common / build_ffn → GPT.setup_optimizer。BASE 运行时拒绝 TP、PP、SP、CP，EP 仅支持全数据组。|nanochat/distributed/planning.py、scripts/distributed_plan.py。多节点坐标、GQA/FFN 切片、专家归属、层区间、批量与内存预算。对照单进程小模型和边界配置。|
|A27|DDP.no_sync → DDPMuonAdamW、native MuonAdamW.step、FSDP2 BlockMuonAdamW、experts.dispatch_ranks 分别有不同归约路径。尚无无通信的跨组顺序检查。|nanochat/distributed/collectives.py。校验顺序、完整参与、大小、类型、切分、缺梯度及循环等待。独立 CPU 数学参考覆盖极端值、空监督、空专家。|
|A28|BASE.save_checkpoint → checkpoint_manager v2 清单和逐秩 optimizer → archive._inventory → DCP 搬运 → BASE 比对 parallel 契约。尚缺独立静态配置与恢复边界对账。|nanochat/distributed 下恢复契约与 archive.py。对照真实格式，测试缺分片、配置漂移、RNG、数据游标、校验失败。禁止执行 DCP 通信和修改历史 checkpoint。|
|A29|无 scripts.distributed_plan 入口或 configs/distributed 示例。|configs/distributed、tests/test_distributed_plan*.py、本文档。执行正常和非法矩阵、CLI、重复发布、异常清理及无通信检查。|

重点风险为梯度全零或重复归约、整除遗漏、PP 跨组死锁、错误的数据并行倍数、恢复状态错位、非有限数、JSON 重键、报告并发覆盖及静态结果被误解为运行时许可。对照历史清单 4.2、4.3、4.6、4.7、4.8、4.9。4.1、4.4、4.5 涉及 CUDA 流、采样、KV、Attention 实际执行，本次不改变这些路径。禁止开启真实并行作业，梯度传播、参数更新、恢复训练、通信时序及性能 A/B 实测留待硬件验收。无性能提升主张。

## 使用指南

在 WSL 项目根目录执行以下命令。默认入口只使用标准库与仓库的轻量配置代码，不导入 PyTorch，不读取设备库存，不启动任何进程组。

```bash
python -m scripts.distributed_plan \
  --config configs/distributed/example.json \
  --dry-run --out outputs/distributed_plan
```

输出为指定目录下的 `plan.json`。必须显式指定 `--dry-run`。同目录写入临时文件并刷盘，复核输入文件摘要后原子创建正式文件。目标已存在、输入发生变化或文件系统不支持硬链接时拒绝发布。重跑请使用新目录。报告中的 `static_only=true` 和 `runtime_verified=false` 始终保留，`runtime_guards` 只列出规划时已知的限制。即使该列表为空，实际运行仍需通过 BASE 模型、硬件、共享文件系统和恢复检查。

### A25 和 A26 的配置与输出

- `parallel` 复用 BASE 参数名。新 `ParallelLayout` 校验正整数、布尔、并行互斥、显存预留、重计算和分布式检查点约束。原 `ParallelConfig` 仍拒绝单进程封装和 TP、PP、SP、CP 运行。旧训练入口的顶层仍只接受 `parallel` 对象，不能直接传入三段规划配置。
- `model` 通过 `GPTConfig` 和 `bind_model_config` 校验与绑定。需显式指定 `compute_dtype`。模型清单支持 native/plain 的标准 MHA、GQA、稠密 FFN，以及 native 普通路由专家和共享专家。超出清单的注意力变体、潜在专家投影、视觉分支等明确拒绝。DDP 和 FSDP2 要求稠密 BF16 或 FP32。FSDP2 还要求逐块矩阵可按行等分、Muon、无 EP、无激活重算。EP 跨整个 DP 组并要求 Muon，专家数必须可均分。
- `training` 必填 `gpus_per_node`、`device_batch_size`、以 token 为单位的 `total_batch_size`。可选 `matrix_optimizer`、`available_mib` 与 `strict_replay`。所有节点同构，组大小满足节点数 × 每节点 GPU 数 = DP × PP × CP × TP。SP 为 1 或与 TP 等宽，EP 复用 DP。显式清单上限为 16,384 个逻辑 rank。全局微批量按设备批量 × 序列长度 × DP 计算，复用 `accumulation_plan` 拒绝非整步累积。
- `ranks` 采用 PP、DP、CP、TP 字典序，给出节点和本地编号、token 区间、专家区间、Q/KV 头和 FFN 切片。区间均左闭右开。SP 位于 CP 分片内，要求 CP × SP 整除序列长度。TP 分别等分 Q 头、KV 头和 FFN 中间维，不隐式复制 KV。PP 余层优先分给前面的阶段，禁止空段。
- `stages` 记录张量名称、本地形状、份数、类型和优化器归属。AdamW 少于 1024 元素时复制，更大时按首维等分。Muon 的 `matrix_owners` 逐个 DP 编号给出完整矩阵区间，`padding` 只用于通信。FSDP2 的参数行和完整矩阵优化器的所有权分开列出。
- `resources.estimate_memory` 同时供 BASE 的 `runtime.preflight` 与静态规划使用。按 FP32 主副本、梯度、两份状态、实际几何缓冲区、DDP 桶、聚合和 Muon 临时区计算，另加激活估计及预留。为覆盖分片前峰值，预算不预扣 EP 或 FSDP2 节省量。示例激活量是配置假设，实际 CUDA 准入需单卡同配置测量。静态估算不保证不发生 OOM，未测量通信库开销与异步重叠。

### A27 的通信检查

`communication.groups` 列出通信组及有序成员，`events` 记录每类操作的输入元素数、重复次数、dtype 和归约方式，`order[rank]` 给出事件下标序列。这里只描述张量族级依赖，`repeat` 是完整窗口内的逻辑次数。实际 DDP 桶重建、FSDP 预取、重计算导致的重放以及层内交错时序需另行实测。

- 原生路径包含有效目标计数、非法梯度投票、AllReduce 或 ReduceScatter、全局范数及参数 AllGather。DDP 只计一次梯度平均。FSDP2 使用行分片 AllGather、ReduceScatter 和整矩阵所有者之间的 AllToAll。
- EP 根据计数矩阵分派和回送路由，回传长度依输入动态变化。可用 `collectives.validate_exchanges(sent, received, routes)` 对照每个来源的总路由数与收发矩阵转置关系。反向回送后私有专家局部除以 DP，不再重复归约。`gradient_reference(sums, targets)` 对每个 rank 的标量梯度和、全窗口有效目标数做 CPU 数学核验，拒绝缺梯度、非有限数及全空监督。
- 可追加 `--trace trace.json`。文件结构与 `communication` 对象相同。检查成员、签名、重复和缺席，并对各秩相邻事件建立前置依赖图，拒绝跨组循环等待或与计划不一致的顺序。该输入是逻辑事件清单，不能直接使用框架的原始内核日志。

### A28 的检查点检查

对已有固定拓扑 BASE v2 边界，可在上面的命令中改用相同模型和批量的规划配置，并追加 `--resume-meta /path/meta_000003.json --resume-sha256 <预先独立记录的元数据摘要>`。只读核验模型绑定、并行契约、优化器秩集合、调度、FP16 缩放器结构、每秩 RNG 摘要和数据游标、词表与模型及优化器文件字节、可选预算账本。未支持的拓扑不能借此声明可恢复。

`recovery.validate_inventory` 也接入现有归档的写入和恢复前检查。每份库存必须含相同步号的模型、元数据和所有优化器分片、一份摘要匹配的词表及可选账本。静态的 128 MiB 窗口计数独立于归档 IO 进程数量。归档旧格式不变。缺失、重复、分片摘要错误、目标冲突、预算倒退等均拒绝继续。实际回载仍由原有 `checkpoint_manager` 和 `checkpoint_resume` 检查完整训练状态。规划器从不反序列化模型或 DCP 数据，故明确保留 `tensor_state_verified=false` 与 `exact_replay_verified=false`。

## A29 实际验收

五份配置在 WSL 下分别执行 `python -S -m scripts.distributed_plan`，禁用 site-packages 后均能输出审计报告。临时目录中的结果如下，字节数为估计值，未做 GPU 测量。

|配置|逻辑 rank 数|累积步数|各阶段每秩估计字节数|逻辑事件条数|
|---|---:|---:|---|---:|
|dp.json|4|4|5914494144|19|
|ddp.json|4|4|6131287392|19|
|fsdp2.json|4|4|5914494144|35|
|ep.json|4|4|8037663936|26|
|example.json|16|8|5181539216、5151129712|280|

```bash
export CUDA_VISIBLE_DEVICES="" NANOCHAT_DTYPE=float32 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PATH="$HOME/.venvs/nanochat-fa2-cu128/bin:$PATH"
out=$(mktemp -d)
for cfg in configs/distributed/*.json; do
  python -S -m scripts.distributed_plan --config "$cfg" --dry-run --out "$out/$(basename "$cfg")"
done
python -m pytest -q tests/test_distributed_plan*.py \
  tests/test_training_config.py::test_accumulation_plan_counts_global_tokens \
  tests/test_training_config.py::test_accumulation_plan_suggests_nearby_valid_batch_sizes \
  tests/test_training_config.py::test_accumulation_plan_rejects_nonpositive_effective_dimensions \
  tests/test_training_config.py::test_distributed_launch_checks_complete_valid_rank_tuple --tb=short
files=(scripts/distributed_plan.py tests/test_distributed_plan*.py nanochat/distributed/{archive,collectives,planning,recovery,resources,runtime,topology}.py)
python -m py_compile "${files[@]}"
uvx --offline ruff check "${files[@]}"
```

最终定向回归 **89 通过，0 失败，0 跳过，24.36 秒**，其中 84 个新用例、5 个既有纯函数用例。语法、Ruff 及已追踪文件 `git diff --check` 通过。

|风险或发现|验证与结果|
|---|---|
|P1，原归档在恢复前按文件名和窗口数校验，完整模型与优化器的秩对应关系要等到恢复后才核对|新增前置库存校验。使用实际临时字节文件验证缺片、错名、同长度改写、重复、符号链接及 DCP 索引损坏的拒绝行为。未调用实际 DCP 载入。|
|P2，开发时恢复测试的输入与预期共享对象|初次扩充时 78 通过、3 失败。夹具改为经独立序列化后再注入异常，原拒绝断言保留。复测通过。|
|4.2、4.3、4.8 数值、零监督及分片|按 0、1、3 个有效目标汇总 0、1.5、1.0，参考梯度为 0.625。对 65504 和 3.3e38 做标量平均参考，异常与零监督拒绝。CPU 分片拼接精确匹配，空所有者无矩阵写回。|
|4.6、4.7 身份、发布、恢复|验证重键、非有限数、Unicode、输入变更、双线程发布、每秩 RNG 摘要与游标、FP16 缩放器和账本约束。RNG 使用本地 CPU 快照，未执行恢复训练。|
|4.9 资源一致性|4 组小型 CPU GPT 的实际张量和缓冲区清单对照原公式、新共用公式与规划器，逐项一致。未测吞吐、显存峰值或 GPU 占用变化。|
|4.1、4.4、4.5 及实际并行行为|未改 CUDA Stream、采样、KV Cache，也未走这些执行路径。未实测多机通信、Loss、反向梯度范数、优化器更新、精确续训或硬件故障注入。|

**PASS WITH LIMITATIONS**。A25–A29 仅完成上述静态范围，后续真实硬件验收需另行安排。未启动训练、进程组、跨秩通信或远程任务。
