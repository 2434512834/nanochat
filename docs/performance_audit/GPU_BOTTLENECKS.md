# 单卡 GPU 热点、端到端计时与适用范围

实测环境为 WSL2 Ubuntu、RTX 4060 Ti 16,380 MiB（SM 8.9）、驱动 621.47、Python 3.10.20、PyTorch 2.9.1+cu128、Triton 3.5.1、NCCL 2.27.5。GPU profiler 数据来自 Kineto/CUPTI。外部 FA2 和 FLA 未安装，Nsight CLI 未在 PATH 中。单卡结果没有多卡推断。

## 稳态结果

表中墙钟为每组 50 次连续更新或生成的耗时除以 50，再对 3 组求均值、中位数和 P95，去掉独立 10 步预热。3 组 P95 采用 nearest-rank，等于三组最大值。机器结果另存每组 CUDA event 步长的 P95、均值、中位数及标准差。2 步带 profiler 轨迹单独采集，其墙钟含探针开销。

固定模型为 2 层、宽 256、词表 8192、Q/KV 头 4/2、序列 256、BF16。BASE/SFT/RL 数据为 2×256；SFT 与 RL 每更新 128 个有效监督或 action token。RLVR 普通 PG 组件每步两条非零优势轨迹，各 64 action token。DPO 每步一个长度 256/224 的偏好对，96 个有效目标；缓存案例重复同一对。CPT/Distill 各一条 256 token 样本。

| 阶段和实验 | 均值 ms/步 | 中位 ms/步 | P95 ms/步 | 主要吞吐 | 峰值分配 MiB |
|---|---:|---:|---:|---:|---:|
| BASE dense eager | 12.82 | 12.98 | 13.05 | 39,945 input token/s | 165.0 |
| BASE fused CE | 13.58 | 13.52 | 13.74 | 37,689 input token/s | 133.8 |
| BASE 手工图 | 8.48 | 8.31 | 8.95 | 60,357 input token/s | 132.1 |
| BASE FP8 | 24.36 | 24.70 | 24.95 | 21,016 input token/s | 178.9 |
| SFT dense | 14.41 | 14.26 | 15.32 | 8,881 有效 token/s | 152.0 |
| SFT sparse | 14.01 | 14.14 | 14.22 | 9,139 有效 token/s | 135.1 |
| SFT Inductor | 8.68 | 8.78 | 8.90 | 14,746 有效 token/s | 85.9 |
| SFT packed SDPA | 18.06 | 18.12 | 18.21 | 7,087 有效 token/s | 156.1 |
| RL dense policy update | 16.47 | 16.59 | 16.76 | 7,773 action token/s | 133.8 |
| RL active-only update | 15.97 | 16.21 | 16.34 | 8,016 action token/s | 116.8 |
| RL Inductor update | 9.00 | 8.82 | 9.48 | 14,222 action token/s | 85.9 |
| RLVR dense PG | 33.71 | 34.46 | 34.73 | 3,798 action token/s | 177.6 |
| RLVR active-only PG | 26.59 | 26.59 | 27.13 | 4,814 action token/s | 126.2 |
| DPO dense | 30.44 | 30.13 | 31.19 | 32.85 pair/s | 174.2 |
| DPO flat CE | 29.36 | 29.22 | 29.71 | 34.06 pair/s | 174.2 |
| DPO skip prompt | 28.14 | 27.98 | 29.04 | 35.54 pair/s | 148.7 |
| DPO pair batching | 19.25 | 19.24 | 19.36 | 51.94 pair/s | 139.8 |
| DPO reference LRU 热命中 | 24.38 | 24.43 | 24.48 | 41.01 pair/s | 174.2 |
| DPO Inductor | 28.43 | 28.46 | 28.50 | 35.18 pair/s | 121.9 |
| CPT 普通文本 CE | 18.36 | 18.97 | 19.22 | 13,941 有效 token/s | 139.8 |
| Distill response CE | 17.01 | 16.92 | 17.22 | 3,763 有效 token/s | 118.5 |
| Distill active response CE | 17.12 | 17.14 | 17.17 | 3,739 有效 token/s | 117.5 |

SFT packed 与连续路径具有不同的注意力边界，表中各自时间只用于归因。独立文档和独立对话不能在等价 A/B 中移除。已测 FP8 使用同一形状和目标，计算精度改变，独立报告。BASE eager 的 fused CE 对照显式关闭 fused 实现，SFT/RL eager dense 保留构造器为原生架构启用的 fused CE。SFT/RL sparse 会连带改用 projected CE，因为这是生产 sparse 路由的一部分。

## GPU 时间如何消耗

下面是同一配置的 2 个 profile steps 累计，单位 ms。覆盖是 GPU kernel、copy 和 memset 区间的并集。未覆盖为 profile window 减并集，包含 CPU 调度、同步、trace 开销及其他等待。CUDA API 同步时间是主机调用持续时间，并不独立加到墙钟。跨流 overlap 用区间交集计算。机器结果的 profile.kernel.top 保留每个配置的 CUDA kernel TOP 20 名称、累计时间和次数。profile.cpu_operator_self_top20 提供 CPU 事件 self time，带审计标记的时间可能嵌套。当前 GPU trace 无 NCCL 通信。

| 路径 | GPU kernel 累计 | GPU 覆盖 / profile 墙钟 | kernel 数 | H2D / D2H | 显式同步耗时 / 次数 | 主要热点 |
|---|---:|---:|---:|---:|---:|---|
| BASE dense | 7.65 | 7.68 / 48.90 | 978 | 0.000 / 0.003 | 0.15 / 4 | Muon/AdamW 点算子、BF16 WMMA GEMM、dtype copy、Math SDPA |
| BASE graph | 6.67 | 6.69 / 21.84 | 960 | 0.000 / 0.003 | 3.06 / 4 | GPU kernel 数近似，缩短 CUDA 调度间隔，optimizer 仍在图外 |
| BASE FP8 | 12.00 | 12.08 / 71.24 | 2,141 | 0.000 / 0.004 | 0.19 / 4 | CUDA copy/cast 与缩放、optimizer 及 GEMM；90 次 _scaled_mm |
| SFT dense | 7.01 | 7.05 / 40.86 | 955 | 0.000 / 0.004 | 0.31 / 4 | BF16 WMMA、optimizer、FP32 GEMM |
| SFT packed | 11.26 | 11.31 / 44.23 | 971 | 0.000 / 0.005 | 0.26 / 4 | 独立对话 mask 的 Math 路线、GEMM 与 loss |
| RL dense update | 9.58 | 9.62 / 48.47 | 968 | 0.004 / 0.004 | 0.21 / 4 | optimizer、FP32 GEMM 和 BF16 Tensor Core，另有 rollout 成本 |
| RLVR dense PG | 26.21 | 26.31 / 81.58 | 1,664 | 0.011 / 0.013 | 12.10 / 10 | FP32 spatial softmax F/B、逐轨迹损失读回、optimizer |
| RLVR active PG | 13.34 | 13.42 / 81.90 | 1,660 | 0.013 / 0.020 | 0.70 / 10 | 相近 kernel 数，稀疏投影与 CE 降低工作量；单 trace 数值有抖动 |
| DPO dense | 39.17 | 39.25 / 75.56 | 2,042 | 0.005 / 0.006 | 0.26 / 6 | FP32 CE 的 spatial softmax F/B、reference/actor 各两次 trunk |
| DPO batching | 19.68 | 19.73 / 51.84 | 1,241 | 0.005 / 0.006 | 0.25 / 6 | 两网络各一次 trunk，右填充仍通过 attention/MLP |
| CPT dense | 12.17 | 12.25 / 48.90 | 972 | 0.003 / 0.011 | 0.39 / 6 | optimizer、BF16 GEMM 与普通文本 CE |
| Distill dense | 8.34 | 8.39 / 46.46 | 971 | 0.004 / 0.009 | 0.34 / 6 | optimizer、BF16/FP32 GEMM；该行是文本响应 CE |

GPU 张量核心证据来自实际 BF16 WMMA/CUTLASS 内核名称。未取得 Nsight Compute 指令/占用率，不能由 kernel 名推导 Tensor Core 利用率。DPO 的 no_grad reference 保持同等计算精度但可能选 Flash SDPA；actor 的 BF16 grad 在该默认配置固定 Math。

同一 GPU 的独立 attention 对照见 [ATTENTION_RESULTS.json](ATTENTION_RESULTS.json)。BASE Math、显式 sdpa-flash、sdpa-auto 均保持完全等长连续输入，本轮分别为 **11.87、12.40、12.44 ms/update**。两个后一变体实际运行 PyTorch Flash F/B，首步梯度相对 L2 约 2.84e−5，峰值约 159 MiB vs Math 的 165 MiB。这个形状未证实 Flash 墙钟收益。SFT 保持相同 packed mask 时，sdpa→sdpa-auto 仍是 Math，分别为 **13.49、13.64 ms/update**；显式 sdpa-efficient 报 No available kernel，GQA 的 4/2 头维无法进入该高效候选。

## 生成、奖励与 verifier

固定 prompt 240 token，两候选共生成 32 token，保留同一 seed/候选顺序和固定步数。第一批生成结果逐 token 比较使用 SHA-256，同种子配对均相同。完整训练的停止、奖励、验算、skip windows、旧策略与 reference 评分另计。

| 生成探针 | 均值 / P95 ms | Generated token/s | 2 轮 GPU 覆盖 / profile ms | 2 轮 kernel 数 | 2 轮同步 ms / 次 |
|---|---:|---:|---:|---:|---:|
| RL Engine 批量 KV | 29.77 / 30.40 | 1,075 | 10.61 / 117.83 | 4,270 | 2.52 / 104 |
| RL 相同 Engine full-prefix | 64.08 / 65.05 | 499 | 34.06 / 180.50 | 7,130 | 8.51 / 128 |
| RLVR 本地 serial GPT.generate | 69.81 / 71.11 | 458 | 41.43 / 226.22 | 8,127 | 19.08 / 134 |
| RLVR 固定种子逐条换 Engine KV | 75.96 / 77.98 | 421 | 42.49 / 231.78 | 7,900 | 13.41 / 198 |

生成 trace 命中 efficient SDPA。RL 缓存加速来自同路由减少全前缀计算。RLVR 逐候选替换虽少了部分 kernel，保留了串行调度并增加了检测、缓存开销。建议先验证保留 per-candidate RNG 的批量共享 prefill，再以真实 verifier 工作负载归因。这里没有直接测得 reward/verifier GPU 空洞、rollout 与训练的绝对占比或多 rank 同步耗时。

## 编译、数值与 GPU 证据边界

- 手工 BASE 图已 capture，157 replay、0 fallback，profiler 看到 cudaGraphLaunch。SFT/RL/DPO Inductor A/B 看到实际 launch；model-only 包装、图树 replay 和 optimizer 自己的编译是不同层次。DPO 因形状 256、224 有一次模型 forward 重编译。进程计数也包含 optimizer，各基准 17–19 unique graphs 不能直接当模型重编译次数。
- 初始化、首步和余下预热单列。BASE eager 首步约 32.59 s，后续变体复用磁盘编译缓存，不能据此比较冷编译时间。SFT/RL/DPO Inductor 首步约 10.97/8.45/16.73 s。独立 capture 用时未从预热分解，在 JSON 中保留计数，不能由首步秒数反推。
- 首步比较 raw loss、梯度的相对 L2/最大绝对差、更新后参数差。图对照精确；DPO cache 首步相同，首次 miss 后实测热命中；DPO batching 梯度相对 L2 约 1.23e−5，若干等目标优化仍有约 1e−3 参数最大误差。接近零梯度时 Muon、AdamW 对归约顺序敏感。上线门槛应以真实同工作量多步轨迹和质量为准。JSON 没有将这些误差自动判为可接受。
- GPU 带 profiler 的标记覆盖合成数据准备、H2D、模型、注意力、MLP、LM head、目标、反向、优化器、CUDA 同步与 rollout。正式 reward、reference 的完整评分链、通信、日志、评估、checkpoint 时间仍需原生路径采集。已提供原生入口 profiler；BASE/SFT 也直接支持原生 train profile。

## 原生小型训练的 Profiler 证据

原生 DPO 与 RLVR 各执行 8 次 CUDA 更新，profile 取中间 2 个 optimizer 边界，均发布 step 8 checkpoint。模型为 1 层、宽 128、词表 267、BF16，DPO 每步固定一对，RLVR 每步 16 候选、两 token 预算，verifier 为 numeric_last。该任务刻意保证有 reward 差异，测的是实际原生执行链。

| 原生入口 | 2 步活动窗口 ms | GPU 覆盖 ms | GPU kernel 累计 ms / 次 | CPU CUDA 同步 ms / 次 |
|---|---:|---:|---:|---:|
| DPO batched | 44.64 | 1.49 | 1.45 / 916 | 0.27 / 7 |
| RLVR active-only | 457.02 | 83.99 | 82.54 / 11,360 | 35.77 / 197 |

原生 RLVR 的已归因设备活动中，rollout_group 发出的活动累计约 33.74 ms。两组 rollout 的主机标记累计 171.31 ms，32 次 numeric_last verifier 共 2.21 ms，优势计算约 0.94 ms。DPO 两次 preference forward 的主机标记累计 13.54 ms。累计 kernel、同步和 region 来自导出的事件，可能包含窗口两侧的边界活动；GPU 覆盖裁到活动窗口。计算标记持续时间时排除了 Kineto 对同一标记生成的 GPU stream 镜像。

另一次 DPO 原生运行将末尾评估和 checkpoint 发布收入尾部 trace。第 8 步后评估主机标记 **5.78 ms**，checkpoint 保存标记 **97.55 ms**，与稳态训练表独立。尾部活动窗口覆盖两个更新边界和终止工作。机器摘要与原始路径见 [NATIVE_RESULTS.json](NATIVE_RESULTS.json)。
