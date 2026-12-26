# 训练资源、预算与检查点保护

## 修改前记录

本次工作基于 main 的 cd653c842443d208b06b96d3e91307753fcd1327，与本机 origin/main 引用差异为 0/0，未刷新远端。工作区存在并行修改、未跟踪的验证与实验文件及历史训练产物。保留它们，限定修改范围为 nanochat 下的 checkpoint_manager、checkpoint_retention、disk_preflight 和新增的 training_ops/resources、training_ops/resource_budget，以及 scripts/training_resources、tests/test_training_resource_ops 和本文档。项目声明 Python ≥ 3.10、torch 2.9.1、psutil ≥ 7.1，实际 WSL 环境未探测。

已有 BASE、SFT、RL、evidence、post_train、indexer、stage、vision 和探针入口经 save_checkpoint 汇总各 rank 的存储估算，预检目标盘，以同目录临时文件、同步写、SHA256 清单和元数据最后发布。恢复经 find_last_step 和 _verify_candidate_checkpoint 检查模型、词表与优化器。Campaign 另有 GPU 计费和损坏版本隔离，优化脚本有 BudgetGuard。只读轮换经 scripts.checkpoint_retention 调用 plan_checkpoint_retention。

已确认缺口包括单盘总量预估缺少模型与优化器分解，预算缺少跨阶段多维预扣，保存时未检查易失挂载和完整浮点状态，轮换仅按步号保留最近版本。理论显存与实测偏差、新预算 I/O 开销及多卡耗时未量化。计划增加独立资源预检、可恢复预算账本、显式保存策略和只读保留原因。保留原训练调度和旧检查点格式。

历史风险重点为异步张量读取、非有限状态、零更新记账、断点回滚、分布式单 rank 失败、误判剩余空间及额外同步。新风险包括双重扣费、掉电后账本倒退、预估过低、并发保存和清理依赖遗漏。推理、采样和 KV 生命周期无执行路径改动，KV 仅估算。

待验收包括小模型参数与实存对照、非有限模型与优化器、低磁盘与易失路径、单 rank 失败、受损最新版本与引用保护、4 对 2+2 步、崩溃重启、跨阶段与时间边界、正式启动预检和同配置 GPU A/B。用户本轮要求暂不验证，以上均为 NOT VERIFIED。

## 使用范围

新增的五个资源模板放在 `runs/training_resources` 下。它们是独立的容量估算输入。统一训练入口继续从实际模型、实际词表与用户训练参数取得架构和批次，单独加载 `--training-ops` 的管理配置。下列命令在 WSL 的仓库根目录执行，本轮均未运行。

```bash
export NANOCHAT_OFFLINE=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled
python -m scripts.training_resources preflight --config runs/training_resources/cpu.json --checkpoint-dir outputs/cpu
python -m scripts.training_resources preflight --config runs/training_resources/4060.json --checkpoint-dir outputs/text-4060-p1
python -m scripts.training_resources preflight --config runs/training_resources/3090.json --checkpoint-dir outputs/text-3090-p1
python -m scripts.training_resources preflight --config runs/training_resources/a800.json --checkpoint-dir outputs/text-a800-p1
python -m scripts.training_resources preflight --config runs/training_resources/a100.json --checkpoint-dir outputs/text-a100-p1
```

预检在 meta 设备构造 GPT 和真实优化器分组，读取本机可见设备与挂载信息，不训练、不写检查点。请把 `--checkpoint-dir` 指向将实际接收文件的目录。输出 `BLOCKED` 及退出码 2 表示缺少硬件、目录不可用、容量不足、批量不整除、预算不够等阻塞。资源估算未执行训练，成功返回也仅表示该资源检查未发现硬阻塞。

| 示例 | 模型与词表 | 单卡微批 × 累积 | 每步输入 | 计划更新 | 时间帽 | 保存 / 评估间隔 |
| --- | --- | --- | --- | --- | --- | --- |
| CPU FP32 | 2 层 64 宽 GQA 4/2，13000 | 2 × 2 | 512 | 4 | 1 小时 | 2 / 2 |
| 4060 Ti 16 GiB | 2 层 256 宽 GQA 4/2，32768 | 1 × 1 | 2048 | 20 | 3 小时 | 5 / 10 |
| 3090 24 GiB | 6 层 768 宽 GQA 12/2，32768 | 1 × 1 | 2048 | 20 | 3 小时 | 5 / 10 |
| A800 80 GiB | D32 DSA 128，32768 | 1 × 128 | 262144 | 131072 | 7 小时 | 500 / 500 |
| A100 80 GiB | D32 DSA 128，32768 | 1 × 128 | 262144 | 131072 | 12 小时 | 500 / 500 |

GPU 示例均使用 BF16 计算和 SDPA，保留 FP32 参数。4060、3090 对应 `scripts.launch_text` 的预览形状。D32 沿用正式计划的规模，7 或 12 小时均不足以完成整个计划，预期应阻塞。按不自动删除任何版本计算后续保存容量，包含初始和终止边界。例中每步 10 秒或 90 秒是配置假设。A800 的峰值、速度和有效比例来自[原先的单卡微批 1 预演](../../实验报告/训练性能与显存/d32_a800_benchmark.md)，条件差异见[历史预检](../../实验报告/训练性能与显存/d32_a800_preflight.md)。其他模板缺少可比数据时，预计监督量留空。所有 `max_supervised_tokens` 仅为上限。正式监督量需要结合数据和掩码审计。

## 估算口径与故障处置

- 权重按实际词表补齐、Embedding 精度和 GPT 参数计算。线性层现有 FP32 参数兼作主权重，所以 `extra_master_weights` 为 0。AdamW 按大张量分片或小张量复制计入两份状态。Muon 按矩阵组补齐分片后计入动量矩阵、行或列方差。
- 单卡预算包含梯度、缓冲、激活、通信、注意力工作区、Logits、交叉熵、优化临时张量和预留。编译和 CUDA Graph 额外占用由 `compile_bytes`、`cuda_graph_bytes` 输入。工作区、稀疏注意力、MoE 和算量均为近似。估算假设标准数据并行，无专家或层卸载。训练不使用推理 KV，另列推理 KV 规模。建议微批只选取能精确保持全局批量的因数。
- `memory.theoretical_bytes` 是预算模型。`historical_peak_bytes` 由操作者提供。`measured_peak_bytes` 在预检阶段为空。需要实测时可在已完成更新的边界调用 `live_resources(model, optimizer, device, checkpoint_dir)`，该函数复用项目的张量存储统计，读取当前进程峰值，不重置分配器。CPU worker 数仅为按可用核心平分的上界，真实数据吞吐未测。
- 发生 OOM 时停止当前进程，保留错误记录，不调用优化器重试，不发布发生异常的状态。下列命令不查询故障设备，返回的候选要求重新预检，退出码 2 表示原训练已阻塞。更换微批会改变数值轨迹，原恢复契约若禁止更换，需要单独建立新实验。

```bash
python -m scripts.training_resources oom --micro-batch 4 --sequence-len 2048 --global-batch-tokens 262144
```

## 跨阶段预算

同一训练任务的主 rank 独占 `training_budget.json.lock`，各 rank 共同接收边界决策。主 rank 用 `TrainingBudget(config, ledger_path, gpu_count=..., stage=..., saved=..., initial_seconds=..., checkpoint_dir=..., checkpoint=...)` 打开账本，CPU 传 0 张卡。配置在同一账本的各阶段和恢复尝试间保持一致。支持正数小时上限 1、3、7、12、24 或自定义值。可同时设置以下限制。

| 键 | 口径 |
| --- | --- |
| max_hours / max_gpu_hours / deadline_utc | 进程累计秒、按实际卡数累计的 GPU 秒、带 UTC 偏移的 ISO 绝对时刻 |
| max_steps / max_input_tokens / max_supervised_tokens | 更新与两种 Token 的全局累计上限 |
| max_flops / max_samples / max_epoch | 估算算量、样本曝光次数、单调的累计 epoch |
| save_reserve_seconds / validation_reserve_seconds | 开始新更新前需保留的保存和评测时间 |
| expected_step_seconds / warmup_steps / window_size | 步时下限、每个阶段预热步数和滑动窗口 |
| planned_steps / planned_input_tokens | 用于估算剩余工作量的全程目标 |

`reserve` 先按本步全局上界落盘，受限却缺计量时拒绝。GPU 时间沿用 BudgetGuard，同时考虑保留时间和热身后 P95。成功后用 `complete` 记实，取消时传 `updated=False` 并传真实已用资源，未传时保留原资源扣费。更新统计与失败尝试消耗需要分开读取。下一次预扣、`snapshot` 或 `close` 统一提交结算。通过 `add_timing` 记录数据准备、训练、验证、存档和恢复阶段，计时只分类一次。时间分类依赖实际接入，未接入阶段的零值不能说明实际零耗时。

异常重启会保守保留尚未结算的整步，并将上次活跃记录至重启之间的间隔计入消耗，可能高估停机成本。账本内置 SHA256，采用原有 Campaign 写入路径同步和原子替换。旧检查点的账本身份和使用量是下限，回滚模型不会退还已消耗预算。恢复时须同时保留账本及检查点，配置不符、账本损坏或倒退时拒绝。每步持久化预扣有 I/O 开销，预算是协作式停止，单步超时或驱动卡死仍需外部进程看护。

```bash
python -m scripts.training_resources budget --ledger outputs/text-a800-p1/training_budget.json
```

使用 `forecast` 查看预热后 P50、P90、P95、剩余步数与 Token、预计完成和预算截止时刻。缺少计划或有效观测时保留空值或使用配置估计。

## 检查点管理

显式 `checkpoint_policy` 将检查本机文件系统、可写性及模型和优化器全部浮点状态，复用原有分布式错误传播。按目录分别汇总磁盘、临时目录和共享内存，同设备预留相加，不跨设备合并剩余空间。挂载排查能识别 tmpfs、ramfs、/dev/shm 等易失路径，无法证明租约终止后云盘仍然存在。正式使用前仍需确认存储生命周期。

预检按 `future_versions` 估计。动态检查采用配置的 `estimated_version_bytes` 与最近已发布版本的保守估计，首次没有历史时只检查预留。实际每次保存前仍按各 rank 待序列化存储、元数据和新词表汇总估算，保留安全空间 `reserve_bytes`。磁盘不足则停止，最后一次写入若仍失败须使用上个健康版本。保留原有 tokenizer 绑定、原子写和清单校验，附加身份、`checkpoint_kind` 和 `training_state_locations` 指向原状态。latest、best、final 的正式索引仍由原标签发布机制负责，milestone、recovery 明确保留，diagnostic 不进入自动选择。

只读计划会检查标签、父模型和下游 JSON 引用，存在未完成写入或最新版本无法恢复时拒绝提供清理候选。范围仅覆盖指定的 `--run-root`，外部引用需另行核实。损坏恢复沿用 `find_last_step(..., purpose="resume", return_details=True)` 与 `quarantine_rejected_checkpoint`，本轮不移动、覆盖或删除任何历史文件。按实际模型目录调整下列路径。

```bash
python -m scripts.checkpoint_retention --run-root outputs/text-a800-p1 --checkpoint-dir outputs/text-a800-p1/base_checkpoints/d32 --keep-recent 2 --future-versions 1
python -m pytest tests/test_training_resource_ops.py tests/test_checkpoint_manager.py tests/test_checkpoint_faults.py tests/test_campaign.py
```

## 回归状态

已实现预算、资源预检、可选保存策略和只读轮换保护。单元测试文件包含非有限分片、单盘预留、预算重放、截止时间、旧版本回退和微批变化。所有命令均未执行，状态为 NOT VERIFIED。GPU NCCL、CUDA Stream、真实参数与优化器更新、长时间吞吐和精确续训尚无本轮测量，正式验收 BLOCKED。若需要退回旧行为，只在新实验中省略训练管理配置，已有账本与恢复契约应保持原样。
