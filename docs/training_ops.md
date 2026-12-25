# 训练工程变更记录

## 修改前记录

- 本地 main 与 origin/main 本地引用均为 cd653c842443d208b06b96d3e91307753fcd1327，左右差异 0/0。未 fetch。已有中文任务、验证、分布式和实验文件改动，含已删除文件和未跟踪的产物。保留原工作树，不切换其他人的分支。新增实现集中在 nanochat/training_ops 和独立脚本。
- 仓库要求 WSL Linux，.python-version 为 3.10，pyproject 固定 torch 2.9.1，支持 CPU 和 cu128。用户本轮暂不验证，未探测已安装软件、GPU、磁盘、语料和检查点内容。
- 依据 regression-audit-policy、llm_training_audit、training_cycle、training_optimization_acceptance、D32 容量与恢复记录及现有代码。已确认 launch_text 和 formal_plan 支持 sft_cycle.bind，local_recipe 支持五种来源、冻结重放、暴露上限和覆盖检查。chat_sft 已区分读取、装箱、反向和成功提交。training_cycle 校验父模型和最终评测，保留原门槛。
- 已确认 bind_view 依赖固定写法，bind 只移除一类参数写法，dry-run 只输出 mid_budget_error，不能用退出码作准入。未确认任何实际数据的缺失量、模型质量、峰值显存和正式可行性。
- 目标是增强混合配方、训练前准入、运行中预算与健康采样、实验追溯及离线恢复。预期触及 scripts/{launch_text,formal_plan,text_inventory,sft_cycle,training_cycle,base_train,chat_sft,stage_train}.py、nanochat/{local_recipe,offline,checkpoint_manager,run_identity}.py，新增 training_ops 模块、配套命令、配置、测试与说明。
- 调用链为单卡启动器 → 计划与数据视图 → 跨阶段 SplitGuard → 本地分词器与配方重放 → BASE / MID / SFT / 后训练循环 → 累积、全局归约、优化器提交 → RunRecorder、训练账本、检查点发布与加载 → 门槛及报告。不会调整默认模型、推理采样、KV、词表或训练监督区域。
- P0 风险包括数据错绑、污染、零监督、失败窗口推进、预算重置、非有限状态发布、断点错配与多 rank 分歧。P1 风险包括高开销采样、重复暴露、训练与验证口径混用、诊断影响 RNG 和吞吐。采样只在明确配置时打开，离线分析独立运行。保留单卡和分布式原有停止与保存边界。
- 待验收范围为三来源有限轮次和空/重复/超长/零目标、变更源字节、冻结身份、溢出重试、梯度与参数差值、监控开关 A/B、4 步与 2+2 恢复、磁盘故障与原子发布、异常重启、索引重建、离线缺件、真实入口、CUDA 生命周期和 NCCL。采样和 KV 路径不在改动范围。所有未执行项目均为 NOT VERIFIED。

## 一、交付范围

本轮按用户最后指令完成开发，暂不验证。代码已写入共享工作树。下表的 INTEGRATED 只说明相应调用已写入原入口，IMPLEMENTED 表示可单独调用的实现。两者均未运行。正式验收为 **BLOCKED**。

按下表 15 个功能项统计，复用并完善已有能力 9 项，新增独立能力 6 项。删除既有工具 0 项。沿用 local_recipe、SplitGuard、RunRecorder、原检查点和预算工具、原训练与评测门槛。新的控制逻辑放在 `nanochat/training_ops/`。现有启动命令保留，正式使用本次准入与运行控制需显式选择 `--training-ops`。仅给子训练脚本设置 `NANOCHAT_TRAINING_OPS` 不会完成全链路准入。

待完成的是与并行开发版本合并后的契约确认、真实数据审计、所有验证及性能标定。自动调节默认关闭。当前不支持中途改变已冻结轮次、将外部评测摘要直接用于晋级，或从 indexer 的中间步恢复优化器。没有修改其他 Codex 的模型算法、评分代码或任何训练产物。

## 二、开发覆盖矩阵

所有行的验证结果均为 **NOT VERIFIED**。以下验证方法为后续计划。

| 功能 | 基线 | 本轮处理及入口 | 状态 | 验证方法与剩余风险 |
| --- | --- | --- | --- | --- |
| 多来源正式 SFT | 已有五种读取器及有限轮次 | launch_text、formal_plan、sft_cycle、text_inventory 和 prepare_exact_view 绑定配方，支持两种参数拼写，BASE 单独建视图 | INTEGRATED | 三来源更新、双重输入、错路径、旧计划重放，注意已有缓存 |
| 质量审计 | 已有 Parquet 规则 | scripts.training_quality 支持多格式、来源、版本化隔离和过滤 | IMPLEMENTED | 异常编码、空回答、角色、复制任务和大语料索引，规则有误报 |
| 分区与近重复 | 已有 SplitGuard | audit_sources、audit_rows、check_inputs 处理精确碰撞、分组、近重复及跨任务隔离 | INTEGRATED | 蒸馏、奖励、回放、开发集交叉污染，LSH 和语义召回未测 |
| 覆盖及有效监督 | 已有样本配额及提交计数 | local_recipe、chat_sft 与 sft_cycle.complete 对照样本、输入和有效监督，校验文件、文档、重复与任务下限 | INTEGRATED | 末批、掩码、空窗、溢出重试、参数差值，打包会改变输入份额 |
| 真实与合成来源 | 已有 MID 构造及人工审阅 | admission.bind_mid_sources、quality 区分来源，绑定长文替换和回放引用 | INTEGRATED | 原生文档长度、拼接声明、模板率及授权，声明需要原始证据 |
| 跨轮次自适应 | 新增 | scripts.training_ops adapt 按开发集信号、冷却、保护权重与最大变化量重新冻结 | IMPLEMENTED | 拒绝测试集、错误协议及低质量输入，反馈偏差待测 |
| 健康与梯度监控 | 已有 layer_monitor 和更新探针 | base_train、chat_sft 接入 TrainingHealth，记录梯度、参数差值、激活、注意力及嵌入采样 | INTEGRATED | 同种子开关对照、多卡和重试，局部采样有盲区 |
| 异常与调节 | 新增 | TrainingHealth 管理趋势、验证退化、预警、可选学习率缩放与停止 | INTEGRATED | 人工注入 NaN、平台期与回退，阈值未标定 |
| 显存及算力 | 新增 | scripts.training_resources preflight 从模型与优化器分组估算容量和微批 | INTEGRATED | 与实际 CUDA 峰值、吞吐比较，编译和临时工作区有偏差 |
| 跨阶段预算 | 已有 BudgetGuard | Controls 与 TrainingBudget 接入 BASE、SFT、stage_train、indexer_train，主 rank 预扣与结算 | INTEGRATED | 多进程同停、进程崩溃与故障重启，可能保守多计 |
| 磁盘和检查点 | 已有原子发布、标签、恢复 | checkpoint_manager、disk_preflight、checkpoint_retention 增加持久化、有限状态、引用和只读轮换保护 | INTEGRATED | 低磁盘、损坏分片、发布中断和回滚，受外部引用影响 |
| 训练尝试及版本 | 新增 | training_cycle 记录运行和重试，training_ops 提供 SQLite 索引、查询、归档、血缘及评测导入 | INTEGRATED | 并发、截断事件、重建、重复导入，老模型可能缺少身份 |
| 历史比较 | 新增 | training_ops compare 分离训练种子、模型、重复题和缺失控制项 | IMPLEMENTED | 固定硬件、协议、样本和预算的多次独立实验，当前没有效果结论 |
| 离线报告 | 新增 | 成功周期可自动导出，training_ops report 可独立读取正在写入的完整事件前缀 | INTEGRATED | 截断日志、转义、夹具排除、曲线抽样，跨文件读取存在时间差 |
| 准入与故障恢复 | 已有启动器和阶段恢复 | launch_text --preflight、--run --resume 加入离线、缺件、预算、身份、停止及恢复入口 | INTEGRATED | 真实启动、信号、无进展超时和损坏状态，系统级网络隔离未测 |

## 三、实际测试结果

用户明确暂不验证。6 个本次新增测试文件全部未执行，未运行 pytest 收集，因此未统计参数化后的用例总数。执行 0、通过 0、失败 0、跳过 0。测试耗时 0，无测试环境和训练进程。没有运行 Python、静态检查、导入、配置解析、数据审计、预检、Dry-run、训练或推理。没有下载语料、清理检查点或修改系统网络。

九类历史风险都保留在后续回归范围内。

| 历史类别 | 需要验证的边界 |
| --- | --- |
| CUDA 异步与生命周期 | 预取流、反向、采样张量释放、Graph 缓冲覆盖和多微批同步 |
| 数值稳定性 | 极端权重、有限梯度和二阶矩、FP16 溢出、BF16 实际更新 |
| 训练正确性 | 有效目标、跨微批归一化、空窗、失败重试、BASE / MID / SFT / RLVR |
| 采样和上下文 | 原采样实现未改，验证监控不耗用训练 RNG、固定种子续训和长度边界 |
| KV 和推理 | 缓存实现未改，诊断前缀和正式推理隔离，回归生成结果 |
| 检查点与恢复 | 原子写入、旧格式、缺失优化器、回滚、账本和健康状态一致性 |
| 数据与分词 | 分区、样本顺序、字节指纹、词表和特殊 Token、训练数据重放 |
| 分布式与优化器 | rank 归约、全局监督分母、分片、单 rank 失败及同步停止 |
| 性能与质量 | 开关 A/B、同步次数、CPU / GPU 峰值、SQLite 开销与长期泄漏 |

## 四、训练正确性

实际提交监督 Token、各来源份额、Loss、梯度、参数差值、优化器状态、精确恢复及文件完整性均无本轮测量，统一为 NOT VERIFIED。未观测值保持缺失，不能填作零。

- BASE 语料清单是装箱前的原始编码统计。MID 清单按训练阶段上下文切窗，列出抽样权重、期望抽取次数和重复下界。RLVR 参考答案只提供参考编码量，预算可按生成上界收费。最终有效量以成功提交的训练计数为准。
- SFT 冻结文件含数据与分词器摘要、索引、分布、样本数和目标量。`coverage` 未指定检查点时只输出计划。指定检查点后读取 `sft_tokens`、`sft_coverage` 和 `sft_exposures.local_distribution`。输入计数含有效的边界 Token，装箱后可与计划略有不同。整轮结束再核对成功提交的样本、监督、重复与份额偏差。
- 微型夹具使用对话、文字复制和实体绑定，CPU FP32，2 层、128 宽、4 个查询头、2 个 KV 头、128 上下文、种子 42。准备比较连续 4 步和第 2 步保存后硬中断再恢复的权重、优化器、目标量、监控和预算。夹具不会进入正式评测成绩。
- 监控仅在显式启用时采样。启用激活诊断需要 eager 和关闭 CUDA Graph。参考注意力分布只覆盖部分查询。逐层健康采样目前接入 BASE 和 SFT，其他阶段使用已有原生统计及新增预算控制。

## 五、资源与预算

风险等级高，实际硬件、盘符、可用空间、实存检查点、单步耗时与温度均未测量。CPU、4060 Ti 16 GiB、3090 24 GiB、A800 和 A100 80 GiB 的输入样例位于 `runs/training_resources/`。资源示例供容量估算，正式训练配方由启动器生成。

- CPU 示例使用 13000 词表。GPU 示例使用 32768 词表。D32 的 BASE 示例为 DSA top-k 128、BF16、单卡、2048 上下文、微批 1、累积 128、每步 262144 输入槽位，131072 步共 34359738368 输入槽位。每 500 步保存和评估。SFT 按最后一个 MID 阶段的上下文重新装箱，有限配方走一轮。
- 4060 和 3090 示范 3 小时，A800 示范 7 小时，A100 和统一管理配置示范 12 小时。按 D32 模板填入的 90 秒每步，单 BASE 阶段就需约 3276.8 小时，尚未计入验证、保存和后续阶段。**7 和 12 小时配置按示例参数都不足以跑完整 D32**。需按实际训练目标、实测吞吐和租约重订计划，禁止以降低评测门槛获取准入。
- 管理模板指定显存上限 80 GiB、预留 6 GiB、CPU 至少空闲 12 GiB 和磁盘额外预留 4 GiB。预留值不是总需求。显存按模型、梯度、优化器、激活、Logits 与工作区估算。磁盘按待保存的模型、各 rank 优化器、元数据、分词器和临时写入估算。`future_versions=264` 用于 D32 基础阶段示范，正式还要覆盖 MID、SFT、后训练、数据视图、索引和报告，不能假设自动清盘。
- 预扣以窗口上界计费，正常提交结算。进程崩溃可保留未结算预扣并计入停机时间。跨阶段编排、额外评测和外部进程时间可能未被阶段账本完整覆盖。应为租约设置绝对 `deadline_utc` 并留足缓冲。预算协作式停止无法约束失去响应的驱动。
- 本轮没有原始或变更后的吞吐、显存及运行时测量，百分比变化全部 NOT VERIFIED。估算、历史参考和实测须分栏记录。

## 六、跨 Codex 集成

**Codex 1** 可通过 `local-sft-v1` 的 `sources` 提供 `id, kind, path, task, domain, origin` 等字段。JSONL 使用 `train.jsonl` 与 `dev.jsonl`，每行含 `messages` 和稳定的 `sample_id`，另外按任务提供 `document_id`、组标识、难度、任务或来源。LCCC 使用 train/val Parquet。verifiable、reasoning 和 zh 继续调用对应的原读取器。zh 须绑定 `manifest_sha256`，完整中文课程沿用 `tokenizer_dir` 和原有分组阶段。训练模板、条件控制、Loss 掩码及任务定义沿用既有模块。模型配置从原始训练计划和模型元数据读取。分组课程不走自动调权。

`runs/training_mixture.json` 展示按监督量混合。`weight_unit` 为 samples、inputs 或 supervised。`source_limits` 和 `min_task_supervised` 分别约束来源及任务，`caps` 控制样本、内容和簇曝光。大文件质量扫描可流式执行，有限配方仍会物化候选记录，需限制池规模并预留内存。样例中的路径、来源标签、上下限及数量都要按实际语料填写。原始声明未经核实不能作为来源授权证据。

替换 MID 长文本可在管理配置内填入以下字段，同时填写两个分区。建议同时填写 `sha256.train` 与 `sha256.validation`。每条 JSONL 记录的 `text` 应为独立文档，并保留文档身份。对应的后续阶段回放别名会跟随替换。

~~~json
{
  "data_sources": {
    "long": {
      "origin": "REAL",
      "long_type": "native_document",
      "train": "data/long/train.jsonl",
      "validation": "data/long/validation.jsonl",
      "dataset_version": "local-v1"
    }
  }
}
~~~

**Codex 2** 的原始 decision、capabilities、eval 和 sft_eval 文件保留原路径。新增 `import-eval` 只接受已完成的开发集摘要，核对外部提供的文件 SHA256、检查点清单和绑定分词器。摘要输入字段如下。

| 字段 | 契约 |
| --- | --- |
| task_id、checkpoint_id | 非空任务 ID 和运行目录下模型的真实 ID |
| status、split、fixture | 固定为 complete、dev、false |
| dataset_sha256 | 开发集 64 位小写十六进制摘要 |
| protocol、sampling | 非空对象，写清评分器、样本集版本、推理参数和种子 |
| metrics | 扁平的有限数字字典，可含 generalization、factuality、multiturn、accuracy.math、regression、checkpoint_errors、tokens_per_second |

导入写入 `development_metrics/evaluation-<摘要>.json`，重新索引后可查询或比较。摘要由评测方负责产生，文件哈希不证明评分正确。导入不更改晋级门槛、最佳模型和封存结果。单独的配比调整还需要开发集观察文件，包含 `split, epoch, protocol, recipe_sha256, tokenizer, labels`。每个标签提供 `quality_approved, loss, accuracy, progress, regression, difficulty, repeat, supervision, coverage`。质量需通过，除非负 loss 外的数值均在 0 到 1 之间。`runs/training_adaptation.json` 默认关闭，确认实际协议一致后在独立配置中显式开启。输出下一轮新文件，原配方及历史摘要不变。

**PENDING INTEGRATION** 包括真实任务清单、评测生产方字段、长文来源与污染标签、并行分支合并和端到端运行。重点协调 `scripts/{launch_text,formal_plan,training_cycle,base_train,chat_sft,stage_train,indexer_train}.py`、`nanochat/{local_recipe,checkpoint_manager,run_identity,offline}.py`。合并后依次回归旧配置、字段冲突、分区隔离、条件控制、断点身份、三来源成功提交、健康开关、分布式归约、故障恢复、外部评测和只读报告。独立接口夹具见 `tests/test_training_operations.py`，不得将其任何结果作为真实模型成绩。

## 七、正式运行准备

当前为 **BLOCKED**。本轮下列命令均未运行。后续在已安装项目依赖的 WSL Linux 环境中依次处理阻塞，再按单独的训练指令开跑。命令使用 Bash，示例路径需替换为真实本地路径，导出文件与报告目录必须使用新名称。

### 1. 环境及微型回归

~~~bash
cd /mnt/d/nanochat
export NANOCHAT_OFFLINE=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled
export NANOCHAT_DENY_EXTERNAL=1
python -m pytest -q tests/test_training_operations.py::test_three_source_committed_epoch_and_two_plus_two
python -m pytest -q tests/test_training_operations.py tests/test_training_*_ops.py
python -m pytest -q tests/test_frontier_mid_sft.py tests/test_sft_recipe_resume.py tests/test_checkpoint_manager.py tests/test_checkpoint_faults.py
~~~

`NANOCHAT_OFFLINE` 和审计钩子限制 Python 应用联网，允许本地进程通信。原生库、外部程序和系统网络隔离需独立确认。没有调整防火墙或服务器配置。微型用例使用 `runs/training_ops_micro.json`，其夹具标记禁止进入正式周期。

### 2. 质量、配方和覆盖

需准备本地分词器快照、BASE train 和 val、MID 七阶段与回放、indexer、正式开发评测、后续任务和自改进所需文件。按配方准备 LCCC、可验证任务、推理语料和自定义绑定任务，或使用另行批准的真实来源配方。核对授权、哈希、协议和覆盖约束。示例关闭外部教师，启用蒸馏需提供已核验的本地教师包。

~~~bash
python -m scripts.training_quality --config runs/training_quality.json --output outputs/quality-v1
python -m scripts.training_ops freeze runs/training_mixture.json artifacts/sft-v1.json --tokenizer-dir artifacts/tokenizer --max-seq-len 4096
python -m scripts.training_ops coverage artifacts/sft-v1.json --tokenizer-dir artifacts/tokenizer
~~~

冻结上下文须匹配实际 SFT 的 `--max-seq-len`。`runs/training_ops.json` 已指定 `sft.recipe`，也可移除此字段并在命令行单独指定 `--sft-local-recipe` 或同义的 `--sft-sampling-recipe`。不能重复指定。启动器按参数名称替换旧的默认对话路径。

### 3. 容量估算、计划与正式准入

~~~bash
root=outputs/zh-managed
args=(a800 --no-teacher --run-dir "$root" --training-ops runs/training_ops.json --mid-budget runs/mid_coverage.example.json)
python -m scripts.training_resources preflight --config runs/training_resources/cpu.json --checkpoint-dir outputs/cpu
python -m scripts.training_resources preflight --config runs/training_resources/a800.json --checkpoint-dir "$root"
python -m scripts.launch_text "${args[@]}" --plan
python -m scripts.launch_text "${args[@]}" --dry-run
python -m scripts.launch_text "${args[@]}" --check
python -m scripts.launch_text "${args[@]}" --preflight
~~~

`--plan` 展开计划，已引用的配方和教师清单必须可读。`--dry-run` 输出预算摘要，需看 `mid_budget_error`。`--check` 检查本地输入和隔离契约。`--stage-data` 建立视图。`--preflight` 会读取真实 GPU、生成或复用隔离视图、核对各阶段文件并编码语料，可能耗费较长时间和临时空间，不启动训练。选择 `--exact-view` 时应在预检、启动和恢复保持一致。

`BLOCKED` 返回非零退出码。缺件清单提供阶段、路径、已有预期摘要和处理说明，未绑定摘要为空。计划构建阶段缺失的配方或教师清单可能先单独报错。`READY_WITH_WARNINGS` 需阅读警告，`READY` 只表示当前准入条件满足。原始 MID 覆盖示例需根据真实语料的每窗口有效监督量校准。

### 4. 正式启动和中断恢复

以下为两个独立操作。训练前须解决时长、设备、磁盘、语料和回归证据缺口。首次启动要求全新运行目录。保留同一工作目录和上文参数数组。

~~~bash
python -m scripts.launch_text "${args[@]}" --run
~~~

中断后保留原目录、配置、账本、分词器、视图、检查点和索引来源。先查看错误、预算和最近版本，再重新准入。不要删除账本或覆盖旧版本。

~~~bash
python -m scripts.training_ops status "$root"
python -m scripts.training_resources budget --ledger "$root/training_budget.json"
python -m scripts.launch_text "${args[@]}" --preflight
python -m scripts.launch_text "${args[@]}" --run --resume
~~~

- 监控、SIGINT / SIGTERM、预算和空间不足可触发安全边界停止。OOM、非有限状态、数据身份变化、写入错误或驱动异常可能来不及保存新版本。`recovery.no_progress_seconds` 可显式设置无进展超时，超时转储栈并退出。
- 缺少可恢复状态、配置改变、重试超限、损坏最新版本、预算不足或已封存选择时停止处理。必要时按既有隔离流程处理损坏版本，从健康检查点制定恢复计划。indexer 只有完成阶段的模型发布，中断后可能需要重跑该阶段。不会自动启动后台重试。
- `status` 列出最近健康事件、训练更新、已发布元数据和失败记录。`forecast` 给出剩余预算与分位步时，有计划步数时给出预计结束。只有最少计划步数时，`cycle_projection` 按预扣后的剩余步数估计，未包含全部额外工作。

### 5. 查看检查点、实际监督与训练记录

示例中首阶段为 stage1。`sft_meta` 取自对应运行的 `status.latest_published`。`eval_sha` 来自评测生产方，`dev_summary` 为第六节约定的开发集文件。

~~~bash
python -m scripts.checkpoint_retention --run-root "$root" --checkpoint-dir "$root/base_checkpoints/stage1" --keep-recent 2 --future-versions 1
python -m scripts.training_ops coverage artifacts/sft-v1.json --tokenizer-dir artifacts/tokenizer --checkpoint "${sft_meta:?set sft_meta}"
python -m scripts.training_ops import-eval "$root" "${dev_summary:?set dev_summary}" --checkpoint "$sft_meta" --sha256 "${eval_sha:?set eval_sha}"
db=outputs/training-catalog.sqlite
python -m scripts.training_ops index "$db" "$root"
python -m scripts.training_ops list "$db" --stage sft
python -m scripts.training_ops lineage "$db" "${checkpoint_id:?set checkpoint_id}"
python -m scripts.training_ops compare "$db" --stage sft --export outputs/compare-sft-v1.json
python -m scripts.training_ops report "$root" outputs/report-v1 --comparison outputs/compare-sft-v1.json
~~~

`index` 可追加多个历史运行目录。比较需至少两个有完整证据的独立运行，缺少对照条件时只展示差异和限制。`archive INDEX RUN_ID` 只改变列表可见性，`--restore` 取消归档。索引损坏时可在新路径重建。轮换命令只输出计划。

如需另开实验，确认完成上一轮并取得同一协议的开发集反馈后，另存显式启用的调权策略。

~~~bash
python -m scripts.training_ops adapt artifacts/sft-v1.json artifacts/sft-v2.json --tokenizer-dir artifacts/tokenizer --policy artifacts/enabled-adaptation.json --observation artifacts/dev-signals.json
~~~

预期生成 `plan.json`、`preflight.json`、`training_status.json`、`attempts/*.json`、`training_budget.json`、各检查点目录的 `meta_*.json` 和训练事件、阶段决策、`promoted.json`、`best.json` 及适用的候选清单。异常时可能有 `failures/*.json`。启用自动报告后，成功周期在 `reports/<attempt_id>/` 生成离线 HTML、Markdown、JSON、CSV 和摘要清单。中断运行可手工导出部分报告。

详细说明见[质量与分区](training_quality_ops.md)、[健康采样](training_health_ops.md)、[资源与检查点](training_resource_ops.md)、[历史比较](training_comparison_ops.md)和[离线报告](training_report_ops.md)。

**最终状态为 BLOCKED。** 代码和接入已写入，短测、生产规模验证与模型真实提升全部 NOT VERIFIED。
