# CUDA Graph 生命周期与显存增长审计

RTX 4060 Ti 上复现了两种增长。只重建 Graph，每个新捕获流使普通池多出两个 cuBLAS workspace。反复在同一解释器运行完整 Base 时，默认的 Python GC 冻结策略还会保留已经退出的训练器。两项修复分别验证。以下 A、B、C、D 表示本次生命周期实验，全部使用编译模型加手动 CUDA Graph。

## 实测结果

下表使用 MiB。A 在第 100 和 1000 次更新后采样，B/C 在第 1 和第 10 个捕获周期的最后一次更新后采样。同进程 D 在初始训练器和最后一个恢复训练器卸载后采样。

| 实验 | 修复前 allocated | 修复后 allocated | 修复后 reserved 首次 → 末次 | 验收 |
|---|---:|---:|---:|---|
| A，连续 1000 步 | 252.288 → 252.288 | 252.288 → 252.288 | 1886 → 1886 | 单次捕获，1997 次 replay |
| B，每 4 步替换 Graph，共 10 次捕获 | 252.263 → 398.513 | 252.263 → 252.263 | 1886 → 1678 | 10 个周期末 allocated 相等 |
| C，释放、同步、GC 后重建，共 10 次捕获 | 252.263 → 398.513 | 252.263 → 252.263 | 1886 → 1678 | 10 个周期末 allocated 相等 |
| D，独立进程恢复 10 次 | 每进程各运行 4 步 | 每进程各运行 4 步 | 独立分配器，见逐次 CSV | 11 段共 44 步与连续训练一致 |
| D，同进程恢复 10 次 | 252.263 → 2694.630 | 24.375 → 24.375 | 1886 → 1678 | 11 次卸载后私有池活跃字节均为零 |

修复后 A 的第 100 和 200 步采样相差 512 字节，第 200 至 1000 步每百步采样均相同。A 的峰值 allocated / reserved 为 1196.251 / 1886 MiB；修复后 B/C 为 1196.251 / 2578 MiB。瞬时捕获峰值与周期末的长驻量分别统计。逐步记录含训练器采样位置、原始字节和计数器。[周期曲线](../outputs/cuda_graph_memory_lifecycle_audit/lifecycle_curve.svg) · [内存池和峰值表](../outputs/cuda_graph_memory_lifecycle_audit/pool_samples_mib.csv)

## 捕获流与普通池

Base 持有 GraphedTrainStep。该对象持有编译模型、捕获流、CUDAGraph、静态 x/y、输出 total 和参数/梯度缓冲对。预热流与当前流通过 wait_stream 建立依赖；捕获后 replay 复制新输入、恢复梯度别名，必要时清零，然后返回输出副本。优化器在捕获范围外更新。每个捕获实例拥有自己的 Graph 和私有池。恢复时从 checkpoint 加载训练状态，再预热和捕获新的 Graph。[执行实现](../nanochat/gpu_profiles/graph.py)

旧 C 的普通池 reserved 从 910 增至 3394 MiB，九次切换共增加 2484 MiB，平均 276 MiB/次。同期周期末私有池 reserved 保持 976 MiB。显式释放时旧 Graph、静态输入、输出及受跟踪的梯度缓冲弱引用失效；仍在训练的模型继续存活。旧私有池可短暂保有已无活跃块的 segment。增加的 allocated 全部由每轮两个 8,519,680 字节的普通池块解释，其余 reserved 是分配器保留的容量。不同运行中的 reserved 受分配器回收影响，旧 B 与旧 C 的绝对值也有差异。[逐流 segment 记录](../outputs/cuda_graph_memory_lifecycle_audit/detail/FoldB_memory.jsonl)

两个新增块的原生栈均经过 getCurrentCUDABlasHandle 和 BF16 GEMM，分别位于前向及 autograd 反向工作线程。独立进程去掉模型与 Graph，只在新流上请求 handle，也能每条流复现 8.125 MiB；改变 workspace 配置后变为 4 MiB。单线程轮换探针在第 32 条原生流达到 260 MiB，第 33 至 100 次请求复用流时维持平台。这证明了流相关 workspace 保留；完整训练在其他环境下是否会无界增长为 UNKNOWN。[训练分配栈](../outputs/cuda_graph_memory_lifecycle_audit/stacks/training_workspaces.json) · [流轮换探针](../outputs/cuda_graph_memory_lifecycle_audit/blas_rotation.json)

第一项修复按宿主线程和 CUDA 设备复用捕获侧流。缓存只持有流，不持有模型、Graph 或 Tensor；不同 Graph 仍分别捕获。旧实现与新实现均未以 empty_cache 清理分配器。C 释放后的弱引用中，复用流和仍在用的模型按预期存活。[修复前代码](../outputs/cuda_graph_memory_lifecycle_audit/graph_before.py) · [释放前后弱引用](../outputs/cuda_graph_memory_lifecycle_audit/runs/FfixedC_memory.jsonl)

## 同进程恢复与 Python 引用环

在同一解释器中反复启动完整 Base 时，训练作用域持有模型、优化器及 graph_step，作用域内定义的函数又通过 __globals__ 指回该作用域。首次更新执行 gc.freeze() 后，这些存活对象进入冻结代。训练器退出、流同步并执行显式 gc.collect() 后仍能通过弱引用找到旧模型、Graph 和静态张量。仅复用流，并执行 recorder 与信号处理器清理，第三个训练器卸载后仍有 708.536 MiB allocated。当时 GC 已关闭，冻结对象计数为 610948。[引用环记录](../outputs/cuda_graph_memory_lifecycle_audit/runs/FfixedI2_ownership.jsonl)

第二项修复增加 Base 参数 `--keep-python-gc`。同进程宿主从首次启动起传入，由宿主管理 GC；独立 CLI 仍沿用原来的默认策略。正式开关复测使用相同的退出清理、同步和显式 GC。初始运行及十次恢复卸载后均只剩 24.375 MiB allocated，受跟踪对象中仅复用流存活。最后一次卸载的普通池依然有缓存，私有池活跃字节为零。开关不会解冻调用者先前冻结的对象。Python 对象计数来自 gc.get_objects()，冻结代不含在这个计数内，故采用弱引用和分配器快照交叉核对。[最终卸载记录](../outputs/cuda_graph_memory_lifecycle_audit/host_final/FfixedI10_memory.jsonl) · [宿主引用记录](../outputs/cuda_graph_memory_lifecycle_audit/host_final/FfixedI10_ownership.jsonl)

## 数值、编译与适用范围

WSL Linux，PyTorch 2.9.1+cu128、CUDA 12.8、FA2 2.8.3。模型为 GQA-2，4 层、宽 512、8 个查询头、2 个 KV 头，BF16、4096、batch 2、累积 2。模型和数据种子均为 2026，所有路径沿用同一千步调度及前次确定性修复，checkpoint 写入独立临时命名空间。审计在实际 Base 源码上插入观测点。每步将两个 microbatch 的 x/y、累积梯度、更新后参数、优化器状态张量、CPU/CUDA RNG 指纹、Loss 和各组学习率与旧 A 的对应步比较。53 份训练记录的字段差异与 replay 回退均为零。B/C 每周期预热后捕获，D 每段各捕获一次。独立进程与同进程恢复均覆盖真实 checkpoint 读写。[逐段一致性表](../outputs/cuda_graph_memory_lifecycle_audit/step_checks.csv) · [逐步原始记录](../outputs/cuda_graph_memory_lifecycle_audit/runs/)

独立 profiler 对照在同一更新位置观察到 OptimizedModule，两侧均有两次 cudaGraphLaunch，73 种 Triton kernel 名称及各自计数完全相同，共 347 次。流生命周期修改保留了该步可观测的编译融合。回归测试 11 项通过，包括真实 replay、宿主线程隔离及模型可释放性。[旧 profiler](../outputs/cuda_graph_memory_lifecycle_audit/detail/FoldP_fusion.json) · [新 profiler](../outputs/cuda_graph_memory_lifecycle_audit/detail/FfixedP_fusion.json) · [回归日志](../outputs/cuda_graph_memory_lifecycle_audit/regression.log)

验收仅覆盖上述单 GPU、固定形状、顺序使用 Graph 的配置。其他 GPU、跨线程同时捕获、不同模型与更长时间窗口为 NOT_RUN。进程外驱动显存及编译器全部宿主内存的归因为 UNKNOWN。本次保留 F 的显式启用方式。
