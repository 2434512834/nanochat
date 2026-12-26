# 07 多卡 BASE 训练

## 修改前记录

基线为 main 与 origin/main 的 ce3656fa8eedbbd4c56006c91279eadbd35d64ea。现有工作区包含 实验报告/训练性能与显存/d32_a800_acceptance.md、docs/审计/facts_review_20261225.md、nanochat/attention/dsa.py、nanochat/optim.py、scripts/indexer_train.py、tests/test_group_advantages.py、tests/test_indexer_observer.py 的修改和未跟踪的审计、数据及实验文件。本项不覆盖这些修改。此前报告的 Linux、Torch 2.9.1+cu128、A800 是历史环境，本次未启动 Python，未检查多卡运行环境。按本轮指令只开发，所有验证留待授权。

已有路径从 torchrun 进入 scripts.base_train，经过 training_config.validate_distributed_launch、common.compute_init、GPT 的 meta 建模与初始化或 checkpoint_manager.load_checkpoint_with_tokenizer、training_routes.parallel 的专家切分、training_routes.recompute.configure_memory、GPT.setup_optimizer，再经 dataloader 的分布式 best-fit 装包、全局监督分母、累积前反向、溢出处理、MuonAdamW.step 的归约、范数与裁剪、分片更新和参数收集，最后由 save_checkpoint、finalize_base_checkpoint 发布模型与各 rank 状态。恢复还会读每个 rank 的优化器、数据与 RNG 状态。现有 DP 在优化器中通信，直接叠加 DDP 会重复归约。Muon 的分片边界必须落在矩阵之间。

范围限定为显式启用的新 BASE 拓扑、启动、内存预检、DDP 归约衔接、恢复契约、未来测试。普通单卡与原有 torchrun 入口、模型结构、优化器数学、默认训练超参数、推理与 SFT 不变。分别参考 [TorchTitan 进程维度](https://github.com/pytorch/torchtitan/blob/main/torchtitan/distributed/parallel_dims.py)、[Megatron 进程组](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/parallel_state.py)、[PyTorch DDP](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/nn/parallel/distributed.py) 的梯度同步机制和 [FSDP2](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/distributed/fsdp/_fully_shard/_fully_shard.py)、[DCP](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/distributed/checkpoint/state_dict.py) 的状态布局。原生 FSDP2 默认按张量维切片，不能对本地片直接执行 Muon。

### 九类风险与验收计划

|风险|后续验收|
|---|---|
|CUDA 生命周期|固定本地设备，图捕获关闭，检查 rank 与设备映射和退出|
|数值稳定|比较单进程参考、原生分片和 DDP，覆盖不等监督数、零梯度、非有限输入和全局裁剪|
|训练计数|核对累积、有效监督分母、成功步与重试，排除两次归约|
|采样与上下文|核对数据与模型随机种子、长度、文档隔离和采样副作用|
|KV 缓存与注意力|保留原模型的训练和评估入口，回归独立文档及专用注意力|
|检查点与恢复|各 rank 完整发布与校验，同拓扑连续 4 步和 2+2 位级比较，断电和丢片注错|
|数据和分词器|核查全部 rank 的指纹、游标、packer、RNG、无丢失重复和跨节点路径|
|分布式与优化器|校验空 owner、整矩阵、AdamW 行片、EP、通信顺序和 rank 故障传播|
|性能与质量|按单机双卡、单机多卡、多节点递进，记录实际峰值、吞吐、通信与收敛，不从静态设计推断收益|

新增风险包括启动参数在各节点不一致、各自挂载同名目录、DDP 梯度重复平均、重启错误选中历史运行、元数据缺少并行约束，以及在通信中途捕获异常造成 collective 错序。预检拒绝不兼容拓扑，恢复绑定已发布状态，不自动变更训练契约。回退方式为新实验不传并行配置，继续使用原入口。绑定新契约的检查点不得绕过契约恢复。

### FSDP2 独立实施前补充

仅在显式 fsdp 开关下，对 CUDA 稠密模型的 Transformer block 使用 [PyTorch 2.9.1 fully_shard](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/distributed/fsdp/_fully_shard/_fully_shard.py)。其 [反向归约](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/distributed/fsdp/_fully_shard/_fsdp_collectives.py) 产生平均梯度的行片。计划在 GPT.setup_optimizer 前完成分片，AdamW 仍处理复制的嵌入、输出和标量，Muon 通过两次行片到完整矩阵的 All-to-All 分别收集梯度与权重，使用现有全局裁剪、完整矩阵内核和原动量布局，更新后反向交换。校验点按原格式逐张量还原。主要新增风险为行顺序、尾部空 owner、DTensor 版本计数、错误二次平均、评估时不等量前向以及收集时显存峰值。验收需单独比较行片往返、完整梯度、动量、权重、全局范数与同拓扑断点恢复。禁止凭接口存在判定为已通过。

## 本次开发范围

**未验证。** 本轮按用户指令没有运行分布式配置校验、Python 导入、编译、CPU 多进程、CUDA、多机或恢复测试。代码接口的存在不能作为可上线、支持 D32、性能提升或续训一致性的依据。没有改动已有优化器文件，没有启动训练。以下为代码设计和待执行验收。

|能力|实现和边界|
|---|---|
|1 数据并行|沿用全世界组分样本、全局有效监督归一和累积。显式配置要求至少两进程，每节点等量。|
|2 DDP|reducer 选择 ddp，训练前向使用 PyTorch DDP。早期微批的前反向均置于 no_sync，最后一批做桶归约。NCCL 用 DDP 平均，Gloo 以 SUM 钩子衔接原有优化器的除法。原模型负责保存、评估。限稠密、定长、BF16/FP32，无 GAP、FP8、EP。|
|3 FSDP2|fsdp 开关由 native 路径执行，单一 CUDA 数据网格。只分片稠密 MHA/GQA block，根模块协调通信，外部 AdamW 参数不分片。当前排除重算、辅助头、专家、FP8、FP16、层监测、在线评估和采样。|
|4 优化器状态分片|复用现有 Muon 整矩阵 owner、AdamW 大张量按首维分片、小张量复制的策略。保留全局范数、裁剪与各 rank 状态格式。没有引入外部 ZeRO 依赖。|
|5 参数分片|FSDP2 只接受首维可整除的矩阵行片。初始构造和恢复仍需容纳完整模型，恢复另需每进程一份 CPU 权重，保存要求主进程能容纳完整 CPU 模型。|
|6 张量并行|已有 stage_train 与 training_routes.parallel.shard_ffns 提供单进程多设备 FFN 分区。新 BASE 不允许 tensor_parallel 大于 1，缺少跨进程 TP 的全矩阵更新和所有权转换。|
|7 流水线并行|拒绝 pipeline_parallel 大于 1。还需切分非局部残差、阶段间激活与梯度传递、调度和可恢复微批边界。|
|8 序列并行|拒绝 sequence_parallel 大于 1，尚未实现归一化、残差与 TP 间的序列分片转换。|
|9 上下文并行|拒绝 context_parallel 大于 1。需证明跨片因果、文档隔离和专用稀疏索引一致性。|
|10 专家并行|native 的 expert_parallel 可等于 data_parallel，沿用既有全组专家路由、私有矩阵和权重合并。该维复用数据组，不能相乘。需配置可整除的专家数，关闭采样和 CORE。|
|11 激活重算|recompute 映射既有 off、block、alternate、mlp。FSDP2 只接入 off。|
|12 通信重叠|DDP 在最后微批反向按 bucket_cap_mb 发起归约，native 复用异步分片归约与收集，FSDP2 的矩阵换组采用同步 All-to-All。实际重叠比例待 profiler 测量。|
|13 分布式检查点|distributed_checkpoint 必须为 true。在线沿用现有原子发布、模型和优化器摘要、各 rank RNG 与游标，保存并行契约及启动 ID。FSDP2 逐张量还原权重。新增独立 PyTorch DCP 全状态归档和还原入口，见下文。|
|14 多节点|scripts.distributed_train 使用固定节点 torchrun，校验 LOCAL_WORLD_SIZE、参数摘要和所有节点读写同一目录的能力。仅限相互信任的节点与共享文件系统。|
|15 弹性故障恢复|默认重启次数为零。可指定固定拓扑有限次重启，需周期存档和唯一 rendezvous ID。只选择已发布、完整、同一次启动的状态。无完整存档、命令行或恢复的训练活动已存在预算上限时拒绝自动重启。并行契约额外绑定 NANOCHAT_STRICT_REPLAY，防止重启时静默更换确定性模式。|
|16 跨世界大小恢复|DCP 允许归档与还原的 I/O 进程数变化。训练拓扑保持原状，尚未实现跨训练 world size 的完整优化器、packer 和 RNG 重排。|
|17 数据顺序|沿用按 rank 的装包游标、种子、数据指纹和监督计数。校验启动参数和检查点身份。缺少独立的跨拓扑顺序协调器。|
|18 监控|记录 parallel_admission、parallel_memory、启动次数、逐 rank 可用及峰值显存。FSDP2 采样监控读取本地真实存储，全张量审计按需恢复完整矩阵。|
|19 异常传播|复用已有加载器和优化器集体检查。DDP/FSDP2 通信中异常直接上抛，由 torchrun 结束同组进程，避免错误路径另入不同 collective。仍须注错验收超时行为。|
|20 显存预检|meta 阶段按完整 FP32 权重、梯度、双矩、缓冲、分组补齐、极分解临时区、DDP 桶和用户实测激活预算估算。检查最小空闲卡，恢复后再次检查保留量。保守估计可能过拒，也无法预测碎片和所有内核临时区。|

## 实现细节

- nanochat/distributed/topology.py 严格解析 JSON，拒绝重复、未知字段、错误类型和与显式 CLI 冲突的开关。未传 --parallel-config 时不导入新包，原 torchrun 路线保持可用。新增配置固定关闭 CUDA Graph、模型外层编译和 continual 混合。预算按原 BASE 规则执行。
- nanochat/distributed/runtime.py 在分配权重前协商参数、模型布局和恢复身份，各 rank 仅创建并关闭自身临时标记。首次启动要求新模型标签。自动重启复用 [torchrun 的作业标识与重启计数](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/distributed/run.py)。手动恢复需原配置和明确步号，不复用旧标签启动全新训练。
- nanochat/distributed/reducer.py 在 DDP 完成梯度同步后只选择本地归属的梯度，绕过原有梯度归约。完整参数收集仍由原优化器完成。多次浮点求和的顺序可能变化，跨后端对照与同路径恢复需要分开验收。
- nanochat/distributed/fsdp.py 对 n 张 R×C 矩阵按 w 个进程分配，每进程最多 k=ceil(n/w) 张。每张本地行片有 R/w 行。通信后从 [w,k,R/w,C] 转为 [k,w,R/w,C]，再合成 [k,R,C]。只对真实 owner 执行原 muon_step_fused，反向交换后通过 DTensor 原位复制到参数，尾部补齐不计入全局范数。保留非分片 AdamW 梯度归约。当前启动仍先分配完整模型，严禁据此推算可训练模型上限。

## 留待授权的入口

所有命令都留给后续 WSL/Linux 验收，当前未执行。先运行独立合成探针，再进入真实数据测试。探针检查跨 rank 不等监督、累积、整矩阵 owner、空 owner、AdamW 复制与行片、裁剪、非有限值拒绝及进程内重载，不能覆盖进程退出和真实存档发布。

```bash
torchrun --standalone --nproc-per-node=2 -m scripts.distributed_acceptance --device=cpu
torchrun --standalone --nproc-per-node=2 -m scripts.distributed_acceptance --device=cuda
torchrun --standalone --nproc-per-node=2 -m scripts.distributed_acceptance --device=cuda --fsdp
```

示例 CPU 配置保存在独立的 parallel.json。GPU 时 activation_mib 必须改为相同模型、长度、精度、微批和重算模式下单卡实测的激活及工作区预算，零值会被拒绝。FSDP2 对照需将 reducer 改为 native 且 fsdp 改为 true。各组均需使用独立的新标签。

```json
{
  "parallel": {
    "data_parallel": 2, "nodes": 1, "reducer": "ddp",
    "expert_parallel": 1, "tensor_parallel": 1, "pipeline_parallel": 1,
    "sequence_parallel": 1, "context_parallel": 1, "fsdp": false,
    "distributed_checkpoint": true, "recompute": "off",
    "activation_mib": 0, "reserve_mib": 4096
  }
}
```

下例依赖已隔离的 NANOCHAT_BASE_DIR、训练/验证数据和已绑定的本地分词器。多节点时按节点总数和总进程数重写配置，每节点在分隔符前添加各自的 --node-rank 和相同的 --master-addr、--master-port。需要固定拓扑自动恢复时另加 --max-restarts 和新生成的唯一共享 --rdzv-id。

```bash
NANOCHAT_STRICT_REPLAY=1 python -m scripts.distributed_train --parallel-config parallel.json -- \
  --device-type=cpu --model-tag=isolated-d4-ddp --depth=4 --attention=mha \
  --attention-backend=sdpa --compute-dtype=float32 --cuda-graph=off \
  --device-batch-size=1 --max-seq-len=128 --total-batch-size=512 --num-iterations=4 \
  --eval-every=-1 --core-metric-every=-1 --sample-every=-1 --save-every=2
```

真实恢复需保持原定 4 步日程，在另一独立实验的第 2 步完整发布后协作停止，再以相同配置和 --resume-from-step=2 重启。逐 rank 对照模型、梯度、优化器、学习率、训练计数、RNG、全局数据指纹和 packer。复现缺片、坏摘要、共享目录不可见、错误启动 ID、错误拓扑及中途进程退出，检查失败是否有界、原检查点能否继续使用。不得从探针、脚本存在或单卡数据推断任何多卡验收结论。

## 独立 DCP 归档开发前记录

沿用本页基线与九类风险清单，追加范围仅限分布式专用模块、独立命令与本页。原 BASE 的 save_checkpoint 发布模型、逐 rank 优化器、meta 及 tokenizers 快照。恢复由 _verify_candidate_checkpoint 检查清单、内容及恢复字段，再由 BASE 加载各 rank 状态与外部数据。新增入口计划在已完整发布且停止写入的目录之外使用 PyTorch [DCP save](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/distributed/checkpoint/state_dict_saver.py)、[DCP load](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/distributed/checkpoint/state_dict_loader.py) 和 [DTensor.from_local](https://github.com/pytorch/pytorch/blob/v2.9.1/torch/distributed/tensor/_api.py) 分片归档原始文件，保持完整矩阵 owner 和各 rank 的随机数与数据顺序。新风险包括归档时发生并发修改、混淆 I/O 组和训练组、错误分片拼接、预算账本回退及不可信反序列化。未来验收需覆盖不同归档并发度、逐文件字节校验、破损或缺片、目录冲突、中断发布及同训练拓扑的真实恢复。本轮仍禁止运行任何分布式验证。

### DCP 交付边界与运行方式

[scripts.distributed_checkpoint](../../scripts/distributed_checkpoint.py) 以 CPU/Gloo 工作者调用 [archive.transfer](../../nanochat/distributed/archive.py)。该命令独立运行，不改变 BASE 在线写入格式，不自动启动训练，也不依赖训练时的设备数量。

- pack 校验一个指定步的已发布 BASE 恢复边界。模型文件、原始优化器分片、元数据、分词器快照及存在预算时的账本按文件逐段归档。原始元数据完整保留学习率日程、训练状态、逐 rank RNG 和装包游标，FP16 要求已有 GradScaler。源目录必须停止写入。
- 每个文件按最多 128 MiB 的全局窗口划分。各 rank 只读本地范围，按一维字节 DTensor 组织 DCP 的存储和重新分片。小尾段补零只发生在归档内部，恢复时按原始长度写回。归档在发布前逐段读回，分别保存原始文件和 DCP 对象的大小与 SHA-256。由于有读回、重复摘要和多次同步，不能将其当作降低在线存档时延的证据。
- restore 先核对独立保存的清单摘要、PyTorch 版本、文件集合和所有 DCP 内容摘要，再由 DCP 加载并分段写入新文件。后续重新进入原生恢复检查并比较所有文件摘要。DCP 元数据可能使用 pickle，务必使用受信任且不可并发修改的共享存储。清单摘要须来自可信记录，不能用不可信目录中现场算出的值代替。
- 两种操作都要求目标的父目录已存在、目标目录尚不存在，且输出在输入树外。以源文件总量加上 512 MiB 和 5% 两者中的较大者作剩余空间预检。实际还受 DCP 元数据、并发写入和配额影响。原件、归档和还原副本共存需要分别预留空间。只支持提供 renameat2 且可原子拒绝覆盖的 Linux 文件系统。失败暂存目录保留排障，不会自动替换、清理已有检查点。
- 原始恢复文件携带完整 Muon 动量和 AdamW 状态，I/O 组只重排字节。禁止通过修改训练 rank 数来解释原优化器文件。当前不导出独立曝光数据库、continual 外部状态，遇到相应配置会拒绝。不会打包训练数据、仓库依赖、其他历史步、跨步标签或整套运行日志。必须另行保留相同数据与环境。恢复旧预算快照前需对账归档以来的额外用量，不能利用历史账本重置消费。

以下命令留待批准后运行，尚未执行。示例用两个 I/O 进程打包、三个进程还原。将 pack 输出的 inventory_sha256 单独保存后填入 SHA。目标路径必须是全新的隔离目录。

```bash
torchrun --standalone --nproc-per-node=2 -m scripts.distributed_checkpoint pack \
  --source "$SOURCE" --step "$STEP" --output "$ARCHIVE"
torchrun --standalone --nproc-per-node=3 -m scripts.distributed_checkpoint restore \
  --source "$ARCHIVE" --inventory-sha256 "$SHA" --output "$RESTORED"
```

继续训练必须另行授权。恢复时将 RESTORED 指向隔离 BASE 根目录下与原标签对应的 base_checkpoints 子目录，匹配原训练数据、启动参数和训练拓扑，通过 --resume-from-step 读取指定步。未来验收应分别覆盖普通 DP、DDP、稠密 FSDP2、EP 的原生恢复，测试 1→2、2→3、3→1 的 I/O 数量变化、文件尾部不足分片、目标已存在、缺少优化器、版本不符和伪造摘要。即使所有字节一致，仍需独立进程完成相同拓扑的 4 步与 2+2 逐位对照。
