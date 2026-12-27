# KDA 与 MHA 训练性能实验

## 修改前记录

- 基线为 `main` 的 `1b6b0b7`，与本地 `github/main` 对齐。工作区已有用户代码、测试及实验产物，实验基于当前工作树。WSL Ubuntu 可用，4060 Ti 可见，项目 Python 为 3.10，PyTorch 为 2.9.1+cu128。
- 已确认 `KimiDeltaAttention` 以通道级衰减为特征，现有 KDA 混合结构使用它，但注册表没有纯 KDA 和 KDA+MHA。GPU 瓶颈和加速幅度待测。
- 配置入口为 `training_cli → base_train → model_config → attention_class → GPT.init_weights/forward → GatedDeltaNet → chunk_kda 或 torch → backward → MuonAdamW`。BASE 按模型配置和优化器组恢复，推理通过同一模型分派及递归 KV Cache。计划新增注意力注册和分派、独立实验脚本及定向测试。
- 九类历史风险中，重点检查异步输入及 CUDA 计时、BF16 误差和有限性、有效 token 权重与更新、采样和上下文边界、文档与 KV Cache 重置、checkpoint 架构和状态、数据及 tokenizer 一致性、优化器参数组与单卡适用范围、后端静默回退和性能误报。
- 验收分为 CPU 注册/缓存与真实 BASE 续训，CUDA 数值与执行路径核验，再运行短程训练矩阵。与仓库现有容差比较 logits、loss、梯度、更新及状态。独立检查 profiler 与计时结果。六层核心对照，八层混合验证精确 75/25。

## 实验约定

核心模型均为 6 层、512 宽、8 头、64 每头、13000 词表、BF16、SwiGLU 1408、RMSNorm、Muon 与 AdamW。输出裁到 13000，存储按仓库惯例补齐到 13056。MHA 使用原有 RoPE，KDA 使用短卷积与通道级递归衰减。等参数量组将 MHA FFN 宽度改为 1756，KDA 继续使用 1408。每层相差的 534528 个注意力参数恰好由 348 个额外的 SwiGLU 隐藏单元补齐。此组 FFN 宽度改变也会影响矩阵运算形状。

驻留输入测量复用活动 GPU 上的固定 token 批次。计时包含前向、损失、反向、梯度累积和一次 Muon/AdamW 更新。真实离线加载组使用项目 tokenizer 和 parquet loader，另由 BASE 测试验证预取、两个微批及 checkpoint。CUDA Event span 包含排队与 GPU 等待。Profiler 的设备活动时间来自独立进程。两类测量各自有不同用途。

数值组对 MHA 使用 SDPA Math 作参考，对 KDA 使用逐 token scan 作参考。记录参考与候选的 logits、loss、梯度、真实参数更新和优化器状态。前向与梯度通过后，单独检验更新和状态的容差。初次参考构建继承了默认 fused CE，后续将普通参考与普通候选统一为 unfused CE。初次输出保留用于追踪。

## 优化核对

| 编号 | 路径与验收要求 |
|---|---|
| M01、M02 | 整个模型的 eager 调度可运行，默认 SDPA 由 PyTorch 选核。显式数学参考使用 SDPA Math。 |
| M03–M05 | 实验支持强制 Flash、Efficient 和 cuDNN，失败保留错误以防自动回退。是否可用取决于形状、语义和本机 PyTorch/CUDA。 |
| M06、M08 | 外部 FA2 2.8.3 已安装，full 路径直接调用其训练算子。 |
| M07 | 仓库有自定义 FA3 加载逻辑。本机离线 FA3 已执行 BF16 前后向和优化器检查，更新门禁超限。 |
| M09、M10 | 已实现 FA2 Chunked、Merged Graph，限连续全窗口。Merged Graph 使用分段前向和统一反向，需要匹配外部 FA2 底层绑定。 |
| M11 | 源码中的 MHA QKV 预打包用于推理。默认训练使用三个投影，实验另有保留权重结构的联合线性投影。 |
| M12–M14、M17 | SDPA/FA2 优化内核与 BF16 线性层已实现。输出是常规投影。Tensor Core 利用率与额外 Triton MHA 优化需硬件计数或新实现。 |
| M15、M16 | 实验支持 CUDA Graph、全模型 compile 与独立 projection/RMSNorm 编译。Graph 包含前向及反向，优化器在图外执行。 |
| K01–K06、K11 | 有逐 token scan、torch chunk、全序列 torch 调度和 FLA。FLA 日志区分 `ChunkKDA` 与 `ChunkGatedDeltaRule`。 |
| K07–K10 | 输入 QKV 使用一次联合投影，FLA 有短卷积和专用 QK L2 kernel。实际 trace 中 L2 在递归 kernel 之外。通道 decay 与 beta 当前由投影后 FP32 操作生成。 |
| K12–K17 | FLA 有 fused RMSNorm + output gate 和自定义反向。实验可单独启用图、编译、块重计算与 FLA 状态重计算。 |
| K18–K20 | 增加实验选项使 FLA 的 32/64 chunk、状态重计算与 QKV 布局独立可测。默认布局与重计算策略沿用原路径。三次布局拷贝可合并成一次，收益由计时决定。 |
| G01–G09 | 仓库有 Triton fused CE、编译 RMSNorm、条件式 fused SwiGLU、Muon 与 AdamW 优化更新，以及图和编译开关。SwiGLU 在整个模型编译时可能走可追踪公式。 |
| G10、G11 | 仓库 profile 中 `tune_gemm` 用于 MoE grouped GEMM。核心组使用 Dense，默认 FFN 和 head 均对齐。等参数组 FFN 宽度 1756 是独立对照。 |
| G12–G16 | BASE 有 pinned memory、Linux 预取、异步 H2D、梯度累积及 CUDA Graph。微基准的 parquet loader 使用同流同步拷贝，BASE 使用独立入口验证异步路径。 |
| G17–G20 | 块重计算和 CUDA Graph 缓冲区复用有现有实现。公开的 trace 可以核对 kernel 数量。GPU 硬件计数、图外优化器启动与 Stream overlap 需单独证据。 |

## 离线复现

在 WSL 仓库根目录执行。此机的 FA2 Python 和 FLA 目录分开，用 `PYTHONPATH` 引入锁定版本。

```bash
export PYTHONPATH="$HOME/.venvs/nanochat-fla-0.6.2"
export NANOCHAT_OFFLINE=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled
py="$HOME/.venvs/nanochat-fa2-cu128/bin/python"

"$py" -m scripts.bench_kda_mha --arch kda --backend fla --numerics \
  --out outputs/kda-verify-new.json
"$py" -m scripts.bench_kda_mha --arch kda --backend fla --profile \
  --warmup 5 --steps 3 --out outputs/kda-profile-new.json
"$py" -m scripts.run_kda_mha_experiment --mode ablate --out outputs/kda-mha-ablation-new
"$py" -m scripts.run_kda_mha_experiment --mode screen --out outputs/kda-mha-screen-new \
  --lengths 512 1024 2048 4096 --batches 1 2 4 8
"$py" -m scripts.run_kda_mha_experiment --mode gates --out outputs/kda-mha-gates-new \
  --lengths 512 1024 2048 4096 --batches 1 2 4 8
"$py" -m scripts.run_kda_mha_experiment --mode formal --screen outputs/kda-mha-screen-new \
  --gates outputs/kda-mha-gates-new --out outputs/kda-mha-formal-new
```

每个输出路径仅用于一次实验。formal 要求配置、长度和 batch 匹配的连续序列数值门禁通过，并用每组 10 个进程、每个 100+100 更新。用相同的 `--mha-backend`、`--kda-backend`、`--mha-option`、`--kda-option` 指定两阶段的候选组合。真实数据组将项目的 tokenizer 目录和 parquet 根目录同时传给 `--tokenizer`、`--dataset`。单个 worker 可用 `--accum` 设置梯度累积，配置相同 token/update 的配对。Nsight 工具未在本机 WSL 的 PATH 中发现。

## 超长上下文边界

固定模型、批次和 KDA chunk 时，KDA 算子工作量随上下文近似线性。MHA 全因果层的注意力算术工作量随上下文平方增长，FlashAttention 避免常驻完整注意力矩阵。以 12K 为基准，128K 的注意力项工作量约为 10.7 倍和 114 倍，1 Mi token 时约为 85.3 倍和 7282 倍。以上是注意力项推算。

单层 KDA 递归状态在每样本 8×64×64 个 FP32 元素时约为 128 KiB。训练还包括短卷积、门控、中间块、FFN、LM head 和优化器。其中仅一个完整 BF16 logits 张量在 128K 时约为 3.17 GiB，在 1 Mi token 时约为 25.39 GiB。训练峰值还会受到 CE 实现、保存策略、重计算、分块损失和持久缓存的影响。128K 和 1M 没有本机实测。

## RTX 4060 Ti 初筛记录

GPU 为 RTX 4060 Ti 16GB，驱动 621.47，PyTorch 2.9.1+cu128，Triton 3.5.1，FA2 2.8.3，FLA 0.6.2。下表为最早一轮 3 次预热加 4 次计时、Batch=1、完整优化器更新的驻留 token/s。该轮使用模型优化器默认学习率，后续测量改用 BASE 的按更新 token 数缩放学习率。机器同时有其他测试任务，短采样的跨进程比例仅供初筛。

| 上下文 | MHA FA2 token/s | KDA FLA token/s | KDA/MHA | MHA 峰值分配 MiB | KDA 峰值分配 MiB |
|---:|---:|---:|---:|---:|---:|
| 512 | 9,816 | 6,589 | 0.67× | 641 | 691 |
| 2,048 | 21,286 | 22,346 | 1.05× | 1,053 | 1,285 |
| 8,192 | 早期脚本输出失败 | 41,087 | — | — | 3,849 |
| 12,288 | 早期脚本输出失败 | 54,882 | — | — | 5,573 |
| 32,768 | 16,066 | 33,686 | 2.10× | 10,809 | 14,102 |
| 65,536 | 4,796 | 资源压力下中止 | — | 21,213 | — |

65K MHA 的 CUDA allocator 预留到 22,880 MiB，远高于 16GB 物理显存，结果包含本机 WSL 的内存压力。65K KDA 将 WSL RAM 与 swap 推至上限，终止信号记录在原始逐进程日志中。此处没有捕获到 KDA 的 PyTorch OOM 异常。

核心 MHA 参数为 32,636,966，KDA 为 35,844,134，相差 9.83%。等参数组两臂均为 35,844,134，512 的 MHA/KDA 驻留值为 8,301/6,248 token/s，离线 parquet 微基准为 9,970/4,847 token/s。两组均属于短初筛。MHA 同宽 FFN 1408 和等参数 FFN 1756 的结果独立记录。

| 512 独立 Profiler | MHA FA2 | KDA FLA |
|---|---:|---:|
| Attention 前向关联设备时间，ms/update | 5.43 | 15.65 |
| FFN 前向关联设备时间，ms/update | 3.63 | 2.67 |
| CE 前向关联设备时间，ms/update | 0.21 | 0.21 |
| Autograd engine 关联设备时间，ms/update | 4.47 | 5.06 |
| Optimizer 关联设备时间，ms/update | 17.50 | 18.96 |
| CUDA kernel 数，四次更新 | 3,596 | 3,969 |
| CUDA kernel 时间区间并集，ms/update | 24.46 | 26.66 |

Profiler 关联时间依赖跨线程相关性，不能按表相加为 wall step。QKV scope 在 MHA trace 中甚至超过其父 scope 的关联值，说明这些时间只适合定位算子，暂不足以给出可信的端到端前后向差值。KDA trace 确认 `ChunkKDAFunction` 及其反向、短卷积与内核 L2。GDN 单独确认 `ChunkGatedDeltaRule`。KDA 的内分块、状态计算、卷积与反向均出现于 GPU trace，后续需要独立消融区分收益。

## BASE 与回归验收

- 两个 CUDA BASE 进程均成功提交 4 次 BF16 更新与独立 checkpoint。同一 parquet、seed、6×512 模型、1408 FFN、每步 1024 输入 token，分两次微批累积。两条轨迹的有效目标计数同为 1008、1024、985、1007。纯 KDA 实际报告六层 FLA。
- BASE 日志记录 MHA/KDA 的首次完整更新为 20.65/80.36 s，其中训练器记录的编译部分为 19.05/31.28 s。这是一次进程观测，编译缓存、自动调优、I/O 与共享机器负载均可改变冷启动结果。
- loader 即使按连续序列训练也会屏蔽合成 padding。微基准已改为读取 loader 的 `supervised_tokens`，对有效目标归一化梯度，并独立计算有效吞吐。最早那轮 loader 的输入 token/s 仍可使用，有效 token/s 字段采用的是早期计数规则。BASE 记录的有效吞吐使用实际目标计数。
- 纯 KDA 的 CPU 严格 4 步对比 2+2 步测试通过，检查逐步输入、loss、梯度、权重、优化器、数据游标与 RNG。前两次工作树测试先后受并发源码变动和 DrvFS 归档超时影响，隔离到 WSL Linux 文件系统后按原标准通过。
- 单卡 BF16 回归覆盖真实 CUDA 前后向、有限参数/优化器状态、有效监督权重、离线 tokenizer/CPU 预取。缓存与文档隔离的定向 CPU 回归为 24 通过。GPU 严格逐位恢复、多 Rank、SM/Tensor Core/DRAM 计数和长上下文生成速度需要单列证据。

执行记录包括 `outputs/kda_mha_01a2b594/base-smoke.sh` 中的两个 BASE 命令，`outputs/kda_mha_01a2b594/exact-resume.sh` 中的 1 个严格恢复测试，以及以下定向回归。

```bash
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest -q \
  -p no:cacheprovider tests/test_vendor_attention.py tests/test_attention_document_state.py \
  tests/test_attention_upgrades.py -k 'kda or delta or adaptive_cache'
```

## CUDA 数值门禁

统一 CE 及 BASE 学习率缩放以后，MHA Math 与 KDA scan 的自比较通过。FA2 对 Math、FLA 对 scan 在连续/独立文档均通过现有 logits、loss、梯度及优化器状态检查，但真实单步参数更新仍超出阈值，集中在 embedding 和 LM head。512 测试配置的参考长度为 128，连续组梯度最大绝对差分别为 0.000366 和 0.000488，embedding 更新后权重的最大差分别为 0.022885 和 0.022940。正式加速结论需要通过这道门禁。

在独立 FLA 算子对照中，合并 QKV 布局与开启 FLA 重计算在长度 65/128、连续/文档分段四个用例均通过，与默认 FLA 的输出和梯度差均为 0。FLA chunk 32 相比默认 chunk 64 的反向在四个用例均超出原容差。chunk 32 保留为实验开关，排除在候选配置之外。对同一优化后端的单项隔离消融有独立参考参数，不能替代架构参考路径的正式门禁。

## Batch=1 的 20+30 步实测

每个组合执行 20 次预热和 30 次计时更新，使用一个独立进程。两臂分别使用外部 FA2 full 和 FLA chunk 64，使用相同的驻留 token 和 BASE batch 学习率缩放。同一上下文的每次更新包含相同数量的输入 token。P50/P95 来自 CUDA step span。

| 上下文 | MHA token/s | KDA token/s | KDA/MHA | MHA 峰值分配 MiB | KDA 峰值分配 MiB | MHA P50/P95 ms | KDA P50/P95 ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 12,946 | 9,708 | 0.75× | 641 | 691 | 37.7 / 55.5 | 52.8 / 67.6 |
| 1,024 | 29,381 | 22,147 | 0.75× | 727 | 859 | 34.6 / 41.6 | 45.8 / 55.4 |
| 2,048 | 44,251 | 31,219 | 0.71× | 1,053 | 1,285 | 45.8 / 51.9 | 57.2 / 145.5 |
| 4,096 | 36,660 | 51,391 | 1.40× | 1,722 | 2,153 | 80.4 / 187.3 | 80.0 / 84.2 |
| 8,192 | 57,703 | 57,996 | 1.01× | 2,999 | 3,849 | 143.9 / 144.8 | 143.9 / 145.0 |
| 12,288 | 47,280 | 44,696 | 0.95× | 4,317 | 5,573 | 238.9 / 351.1 | 270.2 / 321.7 |
| 16,384 | 46,968 | 49,294 | 1.05× | 5,601 | 7,262 | 347.3 / 417.4 | 345.0 / 373.8 |
| 32,768 | 25,691 | 56,248 | 2.19× | 10,809 | 14,102 | 1,150.4 / 1,921.3 | 551.5 / 807.6 |

4K 是这一轮首个 KDA 平均吞吐较高的测试点，但 P50 基本相同，且 12K 比例回落到 0.95。数据不足以确定稳定交叉点。32K 两轮初筛都观察到 KDA 超过 2 倍吞吐，同时它在 20+30 步组多分配约 3.22 GiB，增幅 30.5%。该轮每个上下文的 KDA 分配峰值均较高。512–2K 的 Batch=1 短训练优先考虑现有 MHA，32K 的吞吐探索可优先验证 KDA。最终生产切换需要先处理两种加速后端的更新门禁。

## 各自最佳的已测批次

512–4096 补齐 Batch 1/2/4/8。更长的上下文补齐每次更新至多 32,768 个输入 token 的普通 FA2/FLA 组合。下表只比较驻留输入，按各臂已测吞吐选择批次。不同 Batch 的比值是两臂各自吞吐上限的初筛对比。

| 上下文 | 已测 Batch | MHA Batch | MHA token/s | KDA Batch | KDA token/s | KDA/MHA | MHA/KDA 峰值分配 MiB |
|---:|---|---:|---:|---:|---:|---:|---:|
| 512 | 1/2/4/8 | 8 | 44,109 | 8 | 44,489 | 1.01× | 1,710 / 2,148 |
| 1,024 | 1/2/4/8 | 8 | 67,008 | 8 | 53,783 | 0.80× | 2,985 / 3,839 |
| 2,048 | 1/2/4/8 | 2 | 57,831 | 8 | 56,611 | 0.98× | 1,717 / 7,244 |
| 4,096 | 1/2/4/8 | 4 | 56,735 | 4 | 56,593 | 1.00× | 5,577 / 7,249 |
| 8,192 | 1/2/4 | 1 | 57,703 | 1 | 57,996 | 1.01× | 2,999 / 3,849 |
| 12,288 | 1/2 | 1 | 47,280 | 2 | 46,691 | 0.99× | 4,317 / 10,663 |
| 16,384 | 1/2 | 1 | 46,968 | 2 | 57,498 | 1.22× | 5,601 / 14,086 |
| 32,768 | 1 | 1 | 25,691 | 1 | 56,248 | 2.19× | 10,809 / 14,102 |

2K 时两臂各自最佳吞吐接近，KDA 使用了四倍 batch 和约 4.2 倍分配显存。12K 同为 Batch=2 时，MHA 为 42,411 token/s，KDA 为 46,691 token/s，约为 1.10×。这两个配置的比值与各自最佳 Batch 的比值分别保存。两臂共完成 24 个同配置配对，合计 48 个 20+30 的矩阵进程。普通测量的其余大 batch/长上下文组合未实测，65K 初筛记录见上文。

## 代码变更与历史风险检查

| 文件 | 变更 |
|---|---|
| `nanochat/attention/config.py`、`nanochat/attention/__init__.py` | 注册并分派 `kda` 与 `kda+mha`，沿用 GPT 递归前向与 checkpoint 配置契约。 |
| `nanochat/attention/gdn.py`、`nanochat/attention/fla_train.py` | 实验可分别控制 KDA chunk、重计算及 QKV 布局。CUDA 才进入 FLA，标准与缓存路径继续使用原递归实现。 |
| `scripts/bench_kda_mha.py`、`scripts/run_kda_mha_experiment.py` | 离线单组完整训练、数值门禁、后端检查、独立 profiler、配对矩阵以及 JSON/CSV/曲线。 |
| `tests/test_base_four_step_resume.py` | 增加纯 KDA 严格 BASE 续训用例，复用原有逐步比较。 |

| 历史风险 | 验证范围与状态 |
|---|---|
| CUDA Stream 与缓冲区 | BASE GPU CPU-prefetch 执行并正常退出。检测跨 Stream 的压力循环未覆盖。 |
| 数值稳定 | 连续、文档分段的前向、梯度和优化器状态通过所记录阈值。MHA FA2、KDA FLA 的独立参考更新门禁失败。 |
| 训练正确性 | 两臂真实 BASE 均完成 4 次更新。独立微基准验证梯度与有限状态，使用实际有效目标作为分母。 |
| 采样与上下文 | 定向缓存测试覆盖逐段预填和单 token 输入。长上下文实际生成及 sampling 端到端未验证。 |
| KV Cache 与注意力 | 定向 CPU 回归覆盖文档状态和缓存，CUDA profile 证实算子与配置匹配。生产并发 Engine 未验证。 |
| Checkpoint 与恢复 | GPU 两臂保存成功。CPU 纯 KDA 严格恢复逐位一致。GPU 严格、多 Rank 恢复未验证。 |
| 数据与 tokenizer | BASE 使用同一 13000 词表、parquet 与 seed，四步有效 token 序列一致。 |
| 分布式与优化器 | 单卡 Muon/AdamW 参数组、真实更新和状态均有证据。多 Rank 未验证。 |
| 性能与质量 | 20+30 步全更新测量、独立 profiler、峰值显存与步时。正式跨进程稳定性取决于独立参考门禁。 |

| 分级 | 发现与处置 |
|---|---|
| P1 | 加速后端的实际参数更新未通过本实验独立参考门禁。正式排名与生产切换被阻止。 |
| P2 | FLA 32 chunk 的梯度超差，排除出候选。65K 探测存在本机内存压力，保留成功的虚拟显存读数与中止记录。 |
| P2 | 连续 parquet 批次也可能有 padding。修复微基准的监督计数及梯度归一化，依据 loader 元数据。 |
| P3 | 早期两个峰值字段未初始化导致输出失败。修复后重新测量 8K 和 12K 并保留错误记录。 |

## 隔离消融

512×1，每组单进程 20+30。下表的百分比来自同一后端的单项对照。隔离门禁以同一 FA2 或 FLA 后端作参考，且单独保留与 Math 或 scan 的独立门禁结果。

| 架构 | 选项 | 基线 token/s | 候选 token/s | 变化 | 基线/候选 Allocated MiB |
|---|---|---:|---:|---:|---:|
| KDA FLA | CUDA Graph，修正后两次均值 | 9,479 | 12,658 | +33.5% | 690.8 / 695.8 |
| KDA FLA | FLA 重计算 | 7,773 | 11,447 | +47.3% | 690.8 / 690.8 |
| KDA FLA | 合并 QKV 布局整理 | 7,773 | 11,256 | +44.8% | 690.8 / 689.6 |
| MHA FA2 | CUDA Graph，修正后两次均值 | 15,983 | 19,198 | +20.1% | 640.8 / 646.1 |
| MHA FA2 | RMSNorm 编译 | 17,942 | 15,816 | −11.9% | 640.8 / 640.8 |
| MHA FA2 | 启用 fused SwiGLU | 17,430 | 17,942 | +2.9% | 640.3 / 640.8 |
| MHA FA2 | 启用编译后的 Muon/AdamW | 11,133 | 17,942 | +61.2% | 698.2 / 640.8 |

逐 token KDA scan 测得 69 token/s，SDPA Math 测得 16,900 token/s。这两个数值参考都完成了完整更新。同后端验证过的 FA2 与 FLA 分别测得 17,942 和 7,773 token/s。两种参考和两种加速路径的更新容差差异见门禁章节。

每个 CUDA Graph 计时进程均记录 47 次 replay、零回退，其中 30 次为计时步。修正后包含 capture 的单步耗时 MHA 为约 70–80 ms，KDA 为约 100–200 ms。KDA Graph 给出最大的重复隔离吞吐提升，MHA 已有编译优化器的单次 A/B 提升最大。FA2/FLA 的 fused CE、编译 projection、整体组合，以及 MHA 的联合 QKV 投影均因对应数值门禁未通过而未进入该阶段的吞吐排序。

早期 Graph 微基准把固定除数作为 CUDA 标量传入，replay 的相等性检查会引入同步。改为 BASE 使用的 Python 整数后，以 plain、graph、graph、plain 的次序复测。旧值保留在消融原始日志中。MHA 全模型 compile 的早期参数名检查也已修正，通过底层 GPT 名称比对参数与状态。修正后两组编译门禁完成梯度与状态比较，参数更新仍超出阈值。

按平衡顺序复查 KDA 布局与重计算时，普通 FLA 的两次均值为约 9,762 token/s，FLA 重计算为 10,777 token/s（+10.4%），合并布局为 8,973 token/s（−8.1%）。重计算的峰值预留由 810 降至 796 MiB。合并布局的分配峰值少约 1.2 MiB，但预留为 822 MiB，初次的吞吐收益没有重现，保留为实验开关。

32K×1 的 FLA 同后端门禁通过后，以 20+30 步测试重计算。普通 FLA 为 56,248 token/s、分配 14,102 MiB，重计算为 42,927 token/s、分配 12,951 MiB。峰值分配降低约 1.12 GiB（−8.2%），吞吐降低 23.7%。重计算组仍比同硬件上普通 MHA 的 25,691 token/s 高约 67%，分配峰值也高约 19.8%。

| 架构 | 独立进程 10 次均值 | 标准差/CV | 最低/最高 |
|---|---|---|---|
| MHA FA2 | 正式验收被独立参考更新门禁阻止 | 无 | 无 |
| KDA FLA | 正式验收被独立参考更新门禁阻止 | 无 | 无 |

逐步 P50/P95 可在 CSV 中检查，独立进程间稳定性需要正式重复。实际调用正式调度器后，以退出码 1 拒绝启动，见 `confirmation/formal-gate.log`。

## 独立阶段复测与离线数据吞吐

下表来自单独采样的 512×1、4 步 PyTorch Profiler。前向、反向、优化器使用 CUDA Event 记录阶段 span，包含阶段内 GPU 等待及调度。表中的 CUDA kernel 区间并集按实际 kernel 时间戳计算，活动比例为该并集除以从首个 kernel 到最后一个 kernel 的区间。

| 阶段 | MHA FA2 | KDA FLA |
|---|---:|---:|
| 前向加 loss，ms/update | 8.97 | 30.23 |
| 反向，ms/update | 19.36 | 38.83 |
| 优化器，ms/update | 20.95 | 29.45 |
| Attention 前向关联设备时间，ms/update | 0.37 | 14.16 |
| QKV 与预处理前向关联时间，ms/update | 2.64 | 5.60 |
| FFN 前向关联设备时间，ms/update | 1.20 | 2.53 |
| CE 前向关联设备时间，ms/update | 0.21 | 0.21 |
| CUDA kernel 数，四次更新 | 3,632 | 3,965 |
| CUDA kernel 区间并集，ms/update | 25.13 | 26.82 |
| 采样区间内 kernel 活动比例 | 51.9% | 27.8% |

这一独立采样中，KDA 的前向加 loss span 比 MHA 多 21.26 ms，反向多 19.47 ms。两者的实际 kernel 区间并集仅相差约 1.69 ms/update。按 kernel 实际活跃时间折算，MHA/KDA 为约 20.4k/19.1k 输入 token/s。两份 trace 都出现 BF16 `tensorop_bf16_s16816gemm`。活动比例来自 trace，SM、Tensor Core 与 DRAM 带宽的硬件计数没有测量。

在离线 parquet、512×1、每更新累积 2 个微批、20+30 步的独立 loader 实验中，两臂参与 loss 的 token 数均为 27,289，占 30,720 输入 token 的 88.8%。

| 架构 | 输入 token/s | 有效 token/s | CUDA span 输入 token/s | P50/P95 ms |
|---|---:|---:|---:|---:|
| MHA FA2 | 17,087 | 15,179 | 16,776 | 57.1 / 82.2 |
| KDA FLA | 11,576 | 10,283 | 11,359 | 89.2 / 106.8 |

这两条离线 loader 计时的进程 CPU 使用量均为约 102% 单核。

## 最终状态

**BLOCKED**。架构接入、指定配置、单卡真实 BASE、CPU 严格续训和所列测量已验证。最快候选的独立参考参数更新门禁未通过，因而正式 100+100×10、正式交叉点、跨硬件比较与生产切换结论仍缺证据。

汇总在 `outputs/kda_mha_01a2b594/`。提供 177 条原始记录的 `all-trials.json`、`all-trials.csv`、同批次与各自最佳的 `paired-comparisons.json`、`throughput.svg`、独立 `profile-summary.json` 和逐进程日志。BASE 各保存一份 checkpoint 元数据，权重与优化器 checkpoint 保存在对应的隔离 WSL 运行目录。
