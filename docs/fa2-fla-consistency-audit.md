# FA2 与 FLA 数值一致性专项

## 验收计划

基线为 `main` 的 `c025327`，跟踪文件与 HEAD 一致，已有未跟踪实验目录保留。环境为 WSL、RTX 4060 Ti 16GB，沿用本地 FA2 和 FLA 0.6.2。上一轮证据见 `kda-mha-numerical-followup.md`。发布维持 BLOCKED。

影响面为新专项诊断脚本和 BASE 恢复测试。沿 `BASE → GPT → Embedding → Attention/FFN → LM Head/CE → 微批梯度归一化 → 全局裁剪 → MuonAdamW → Checkpoint` 检查。已知不同后端的小梯度差异会通过 AdamW 放大。待核实最早的分歧边界、短卷积与递归数学的贡献、长上下文状态和时延长尾能否复现。生产修复仅针对本轮能重现并定位的缺陷。

验收包含受控同输入切点、逐层差值、独立 FP64 AdamW 和递归参考、原门禁、多步轨迹、4 步对 2+2 步恢复，以及独立的 4K 时延诊断。重点检查 CUDA 缓冲区生命周期、低精度归约、监督目标归一化、文档及块边界、注意力路径、RNG 与 checkpoint、数据游标、优化器状态、异步计时。未修改生成与分布式实现，有限单卡结果不会外推到相关路径。无放宽阈值、切换默认后端或排名安排。

## 验收状态

| 项目 | 状态 | 实测范围 |
| --- | --- | --- |
| FA2 对 SDPA Math、FLA 对 Scan 的原参数更新门禁 | FAIL | 512 Token、6 层、13,000 词表、同一真实数据窗口，两臂均有 Embedding 和 LM Head 超差 |
| 相同后端 Graph 对 Eager | PASS | FA2 与 FLA 各 2 次配对微批 replay，loss、梯度、权重、优化器张量逐位一致 |
| FP64 AdamW 独立重建 | PASS | 两对后端的真实梯度与裁剪，已采样步的 Embedding 和 LM Head 更新、动量与原契约一致 |
| FLA Chunk 32 和 64 对 FP64 Scan | FAIL | 38 个 BF16 用例的输出和最终状态通过，反向两种块宽均超差 |
| IEEE 点积候选 | PASS / FAIL | 65 Token 的 FP32 四个组合通过，生产关注的 BF16 四个组合仍失败 |
| 跨后端 100 步短程 | FAIL | FA2 第 20 步、FLA 第 4 步起在已采样检查点超差 |
| CUDA BF16 FLA 的真实 BASE 精确续训 | PASS | 9 个单卡用例，纯 KDA 至 12,288 Token，混合至 4,096 Token，包含真实 Graph replay |
| MHA 4K 长尾根因 | BLOCKED | 成功采集本轮分段计时和遥测，原口径复测 0/30 个超过 100 ms，本轮未复现原长尾 |
| 正式发布和 100+100 步 × 10 进程架构排名 | BLOCKED | 必要数值门禁未过，未启动排名 |

## P1 源码位置与原始门禁复验

| 问题 | 位置 | 本轮定位 |
| --- | --- | --- |
| FA2 参数更新超差 | [`dense.py`](../nanochat/attention/dense.py#L77)、[`fa2_train.py`](../nanochat/attention/fa2_train.py)、[`optim.py`](../nanochat/optim.py#L41) | 相同 Embedding 和 Q 投影后，第 0 层 attention 输出在进入 `c_proj` 前出现 `0.0078125` 最大差。单独固定 Q/K/V 和反向信号也复现 FA2/Math 差异。 |
| FLA 参数更新超差 | [`gdn.py`](../nanochat/attention/gdn.py#L86)、[`gdn.py`](../nanochat/attention/gdn.py#L166)、[`fla_train.py`](../nanochat/attention/fla_train.py#L23)、[`delta_chunk.py`](../nanochat/attention/delta_chunk.py#L8) | 相同 Embedding 和 QKV 后，第 0 层 `c_proj` 输入最大差 `0.125`。短卷积、Q/K 归一化和递推反向分别用独立探针检查。 |
| FLA 两种 Chunk 反向超差 | [`fla_train.py`](../nanochat/attention/fla_train.py#L46)、本地 FLA 0.6.2 的 `fla/ops/kda/chunk.py` | 直接驱动 FLA 递推仍失败。跨块 K/V 有非零信号，FP32 Scan 与 BF16 末端梯度舍入对照均通过。剩余差异在 FLA 内部递推与反向计算链，仍未定位到单个 Triton 算子。 |

同一真实、打包文档训练输入包含 512 和 495 个监督目标。模型与种子均沿用上一轮对应 512 Token 用例。权重规则维持 `atol=6e-4, rtol=1e-5`。

| 后端配对 | 上轮 Embedding 超差 | 本轮 Embedding 超差 / 最大绝对差 | 上轮 LM Head 超差 | 本轮 LM Head 超差 / 最大绝对差 |
| --- | ---: | ---: | ---: | ---: |
| FA2 对 Math | 332 | 334 / `0.032386` | 2,103 | 2,103 / `0.000866021` |
| FLA 对 Scan | 970 | 970 / `0.032457` | 5,574 | 5,574 / `0.000866022` |

原始结果见 [FA2 原门禁](../outputs/fa_consistency_c025327/original-gate-mha.json)、[FLA 原门禁](../outputs/fa_consistency_c025327/original-gate-kda.json)和[上一轮证据](../outputs/kda_mha_numerics_686a3b2/)。

固定同一 BF16 Q/K/V 和上游梯度时，Math FP32 对 FP64 的前向最大误差为 `3.812e-7`。Math BF16 和 FA2 BF16 的前向最大误差分别为 `0.007804` 和 `0.007821`，Q 梯度相对 L2 分别为 `0.165%` 和 `0.271%`。按当前算子检查阈值，Q 梯度分别有 0 和 52 个超差。安装的 FA2 路径用 BF16 执行，FP32 与 FP64 对照由 Math 执行。

附加的六层、320 词表、128 Token 应力对照记录各子模块输出和梯度，以及模块参数超差坐标。两臂微批有效目标数为 121 与 107。FA2、FLA 的 Embedding 梯度最大差分别为 `4.02e-7`、`6.69e-7`，LM Head 梯度最大差为 `2.73e-4`、`3.42e-4`。约 50% 的 Embedding 参考梯度绝对值不超过 `1e-7`。该小词表用例的 LM Head 更新通过，真实 13,000 词表用例仍超差。逐层最大误差、相对 L2、余弦、符号一致率、P50/P95/P99、近零比例和完整超差扁平坐标见[逐层原始数据](../outputs/fa_consistency_c025327/layers-coordinates.jsonl)。对按调用拼接的层记录，`tensor_shapes` 保留各调用的张量尺寸，可用来还原坐标。

## AdamW 与训练轨迹

FP64 参考读取每臂的实际梯度、更新前权重或 master 权重及动量，并重新计算全局梯度范数、裁剪系数、`m`、`v`、两项 bias correction、epsilon、解耦权重衰减及最终权重。在[独立裁剪复算](../outputs/fa_consistency_c025327/layers-independent-clip.jsonl)中，六层应力用例的实际裁剪系数约 `0.671`，与 FP64 最大差 `3.01e-8`。两条加速臂的 Embedding 一阶动量重建最大误差分别约 `3.09e-13` 和 `5.23e-13`，二阶约 `3.85e-18` 和 `5.11e-18`，更新后 Embedding 权重约 `2.38e-7`。FA2 的 115 个 Embedding 更新超差坐标中，101 个梯度符号不一致（含零和非零），FLA 为 310/325。超差坐标的参考梯度绝对值中位数分别为 `1.67e-8` 和 `4.81e-8`。

在短程轨迹的五个检查点中，独立 FP64 裁剪系数最大误差 `8.60e-8`，Embedding 和 LM Head 权重重建最大误差 `4.77e-7`。实测支持上游小梯度差异经 AdamW 自适应归一化放大的解释，尚未发现生产 AdamW 算式错误。两条 Math/Scan 参考自身的 BF16 对 FP32 应力对照也有权重超差。

两层、宽 128、64 Token、每步两次微批，总计 100 个固定种子训练窗口。表格中的数值为 Embedding 权重最大绝对差，状态取全模型权重门禁。KDA 第 4 步首先超差的是 `x0_lambdas` 的一个元素，差 `0.001062`。

| 更新步 | FA2 对 Math | FLA 对 Scan |
| ---: | --- | --- |
| 1 | PASS · `0` | PASS · `0` |
| 2 | PASS · `8.79e-5` | PASS · `5.71e-5` |
| 4 | PASS · `5.81e-4` | FAIL · `1.83e-4` |
| 20 | FAIL · `0.04489` | FAIL · `0.07609` |
| 100 | FAIL · `0.04411` | FAIL · `0.08395` |

第 100 步的固定验证 Loss 差分别为 `5.91e-5` 和 `1.14e-5`，两条轨迹在采样点的梯度、参数和优化器状态均为有限值。FA2 的 Embedding 最大差从第 20 步到 100 步略降，FLA 进一步增大。训练和验证 Loss、梯度与更新范数、逐模块状态差和超差坐标见[原始训练轨迹](../outputs/fa_consistency_c025327/trajectory-coordinates.jsonl)。验证切片由独立种子生成，结论限于短程数值实验。

## FLA 分块及归一化候选

覆盖长度 31/32/33、63/64/65、127/128/129、512、1024 和 4096。连续输入为 2 Batch × 2 Head，分别含快慢衰减，打包补测为一批两文档。两次独立反向分别使用后段输出损失和最终状态损失，在叶子张量累积。初态为非零随机张量。65 与 129 额外切换重计算。冻结输入，直接用 FP64 逐 Token 更新计算参考。前向与状态采用 `atol=0.03, rtol=0.02`，梯度采用 `atol=0.001, rtol=0.05`。

| Chunk | BF16 用例 | 输出及最终状态通过 | 梯度失败 | 65 Token 前缀 K/V 范数 | 4096 Token K 梯度相对 L2 |
| ---: | ---: | ---: | ---: | --- | ---: |
| 32 | 19 | 19 | 19 | `15.1169 / 2.2957` | `0.584%` |
| 64 | 19 | 19 | 19 | `15.1129 / 2.2952` | `0.598%` |

4096 Token 连续用例的 K 梯度符号一致率分别为 78.29% 和 78.25%，约 59.1% 的参考元素绝对值小于等于 `1e-7`。该用例分别有 3,305 和 3,664 个 K 梯度坐标超差，记录保留误差分位数和初态、衰减、beta 等梯度统计。

额外的 20 个舍入对照中，FP32 Scan 对 FP64 的梯度相对 L2 最大为 `6.42e-6`。将 FP64 的两个目标的梯度分别按各 FLA 输入类型舍入并做相同叶子累积，梯度门禁仍全部通过。FLA 梯度与该末端舍入参考相比仍有 3,567 个 chunk 32 坐标、3,738 个 chunk 64 坐标超差。差异在 31 Token 单块输入即出现，跨块梯度测得非零。详见[完整分块矩阵](../outputs/fa_consistency_c025327/chunks.jsonl)和[末端舍入对照](../outputs/fa_consistency_c025327/chunk-rounding.jsonl)。

追加[同值 FP32 输入对照](../outputs/fa_consistency_c025327/chunk-fp32.jsonl)，将相同的 BF16 可表示 Q/K/V 提升到 FP32 后交给 FLA。在 31、65、129 和 512 Token 的 20 个用例中，两种块宽各通过 5/10。65 Token 连续输入的 K 梯度超差从 BF16 的 66/27 个降至 3/3 个，说明提高输入精度可以缩小差异，内部数值路径仍需验收。该 FLA 版本的 Triton 点积有独立精度设置，例如 `chunk_fwd_intra.py` 的三角求解和 `chunk_bwd_intra.py` 的反向点积。

在相同 65 Token FP32 输入上，实验进程同时指定 `FLA_TRIL_PRECISION=ieee` 和 `TRITON_F32_DEFAULT=ieee`。Chunk 32/64 及重计算开关四个组合均通过原门禁。K 梯度相对 L2 分别降至 `2.74e-7`、`3.73e-7`。这一对照验证了内部点积精度对该 FP32 样本的影响，两项设置各自的贡献尚未分离。见 [FP32 IEEE 对照](../outputs/fa_consistency_c025327/chunk-fp32-ieee.jsonl)。

同样设置应用于 BF16 输入后，65 Token 的四个组合仍失败。在每个重计算模式下，Chunk 32 全部梯度的超差元素由 160 变为 162，Chunk 64 由 119 变为 147。K 梯度相对 L2 分别为 `0.490%` 和 `0.453%`。提高 FP32 点积精度无法消除 BF16 路径现有的误差，该候选仅进入实验脚本。见 [BF16 IEEE 对照](../outputs/fa_consistency_c025327/chunk-bf16-ieee.jsonl)。

同输入短卷积的 FLA 实现对 FP64 结果舍入成 BF16 后最大差 `0.00098`，Scan 最大差 `0.015625`。Scan 中 BF16 乘积先舍入。近零 Q/K 探针中，FLA 使用分母内 `+1e-6` 的归一化，Scan 使用 `F.normalize` 的范数下限和 FP32 输出。两条独立 FP64 公式对近零 Q/K 的输出最大差 `0.62983`，说明存在算法契约差异和计算精度差异。留在实验脚本中的候选改用 Scan 的归一化规则，再进入原 FLA 递推。在六层应力用例中，Embedding 超差由 325 增至 344，最大差约 `0.01623`，第 0 层 `c_proj` 输入仍差 `0.125`。候选未通过原门禁，生产路径保持基线。见[前处理数学探针](../outputs/fa_consistency_c025327/frontend.jsonl)和[候选前后](../outputs/fa_consistency_c025327/kda-norm-candidate.jsonl)。

## 真实 BASE 精确续训

| 模型 | Token | 独立文档 Eager | 连续文档 CUDA Graph |
| --- | --- | --- | --- |
| 单层纯 KDA | 128 | PASS | 未测 |
| 单层纯 KDA | 512 | PASS | PASS |
| 两层纯 KDA | 4,096 | PASS | PASS |
| 两层纯 KDA | 12,288 | PASS | PASS |
| 四层 75% KDA + 25% MHA | 4,096 | PASS | PASS |

单卡 RTX 4060 Ti、宽 64、BF16、每次更新累积两个微批。混合模型的 MHA 层沿用 BASE 现行 SDPA 配置。真实 BASE 入口和实际 FLA 运行都由测试断言。每个用例逐位比对连续四步与从第二步 checkpoint 恢复的四步输入和标签、Loss、梯度、权重、优化器张量、数据游标、CPU/CUDA 与 Python/NumPy RNG、最终 BPB。Graph 用例确认完成实际 replay。见[六个初始用例](../outputs/fa_consistency_c025327/resume-254397.log)、[三个长上下文 Graph 用例](../outputs/fa_consistency_c025327/resume-257385.log)和[用例代码](../tests/test_base_four_step_resume.py#L232)。

## MHA 4K 时延诊断

每模式 20 步预热、30 步取样。前三个对照的计时点逐步同步，Profiler 独立采集并报告 CUDA kernel 执行区间并集。队列复测直接重用旧 benchmark 的批末同步方式。GPU Stream 事件区间包含流上空闲时间，完整 Step 墙钟包含输入、派发、优化器与同步耗时。

| 模式与计时口径 | P50 ms | P95 ms | P99 ms | 均值 ms | 标准差 ms | CV | 有效 Tokens/s | 超过 100 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager 常驻，墙钟 | 79.55 | 80.48 | 80.63 | 77.47 | 2.91 | 3.76% | 52,872 | 0/30 |
| Graph 常驻，墙钟 | 71.49 | 71.87 | 72.19 | 71.49 | 0.21 | 0.29% | 57,291 | 0/30 |
| Eager 数据加载，墙钟 | 76.10 | 82.79 | 91.65 | 77.34 | 3.83 | 4.95% | 52,808 | 0/30 |
| Profiler，墙钟 | 74.69 | 77.17 | 79.14 | 75.09 | 1.26 | 1.68% | 54,546 | 0/30 |
| Profiler，GPU kernel 并集 | 69.61 | 69.71 | 69.74 | 69.60 | 0.07 | 0.10% | — | 0/30 |
| 旧队列口径复测，CUDA 步间事件 | 72.56 | 73.38 | 73.39 | 72.64 | 0.44 | 0.60% | 57,307 | 0/30 |
| 旧队列原始样本，CUDA 步间事件 | 80.40 | 187.25 | 204.95 | 112.76 | 44.17 | 39.17% | 36,660 | 14/30 |

复测 trace 记录真实 FA2 kernel，Graph 共 47 次 replay（含预热），0 回退。四个诊断进程的计时区没有新增 Dynamo 编译计数或 allocator retries。实际数据加载的单步最大等待 20.26 ms，对应同轮最长墙钟 95.00 ms、Stream 74.76 ms。常驻 Eager 的进程调度等待最大 3.93 ms。NVML 约每 200 ms 采样，所见温度 43–48 °C，SM 频率 2790–2805 MHz，功耗低于 165 W 限值。Linux 进程和 CPU 压力诊断随逐步结果保存，原慢步缺同期数据，Windows 侧后台活动也未逐步归因。所有样本均保留。首次诊断误用了小词表模型和 13,000 词表输入，触发索引断言，失败日志保留。采用历史原模型构建器后四种诊断均成功。见[旧原始样本](../outputs/kda_mha_01a2b594/followup/screen/trial-0003-mha-fa2-4096-1-plain-resident.json)及[本轮原始计时、NVML 与约 81 MB Chrome trace](../outputs/fa_consistency_c025327/diagnostics/)。

## 回归范围与复现

- CPU 定向回归 128 通过、26 跳过。覆盖 BASE 轨迹、文档隔离、数据游标、优化器梯度策略、Attention 参考公式。见[CPU 日志](../outputs/fa_consistency_c025327/regression-cpu-257786.log)。
- GPU 定向回归 133 通过、1 跳过。覆盖精度、CUDA Graph 梯度累积和打包 FA2、AdamW 恢复、文档边界与梯度策略。新增 BASE GPU 用例单独执行，9 项通过。见[GPU 日志](../outputs/fa_consistency_c025327/regression-gpu-257859.log)。
- 历史风险检查覆盖 CUDA 生命周期、数值稳定性、BASE 监督归一化、文档边界、注意力执行路径、checkpoint/RNG、数据游标、单卡优化器和性能计时。多卡/Ranks、通用生成和采样、MID/SFT/RLVR、大模型长训、4K 以上性能、真实数据长上下文训练质量未验收。剩余范围与本次诊断脚本和测试改动的调用链独立，正式发布继续 BLOCKED。
- 收尾时工作区出现另一路 SFT 指令归一化和监督损失改动，涉及 `nanochat/reasoning/instruction_normalization.py` 和 `nanochat/supervised_loss.py`。本次 BASE 和 Attention 验收使用其各自的运行或快照版本，逐层与数值报告不覆盖这些 SFT 改动。

在 WSL 仓库根目录运行。脚本默认使用已经安装的 PyTorch 2.9.1+cu128、FlashAttention 2.8.3、FLA 0.6.2，支持 `NANOCHAT_AUDIT_PYTHON`、`NANOCHAT_FLA_PATH`。原门禁和 loader 诊断可用 `NANOCHAT_AUDIT_TOKENIZER`、`NANOCHAT_AUDIT_DATASET` 指定本地输入。用新的 `NANOCHAT_AUDIT_OUT` 可保留原始诊断文件。

```bash
audit=outputs/fa_consistency_c025327
NANOCHAT_AUDIT_OUT="$PWD/$audit/repro" bash "$audit/run-numerics.sh"
NANOCHAT_AUDIT_OUT="$PWD/$audit/repro" bash "$audit/run-original-gates.sh"
NANOCHAT_AUDIT_OUT="$PWD/$audit/repro" bash "$audit/run-resume.sh"
NANOCHAT_AUDIT_OUT="$PWD/$audit/repro/diagnostics" bash "$audit/run-diagnostics.sh"
NANOCHAT_AUDIT_OUT="$PWD/$audit/repro/diagnostics" bash "$audit/run-tail-queued.sh"
NANOCHAT_AUDIT_OUT="$PWD/$audit/repro" bash "$audit/run-regression.sh" cpu
NANOCHAT_AUDIT_OUT="$PWD/$audit/repro" bash "$audit/run-regression.sh" gpu
```

## 待人工审批的跨后端验收方案

原权重和梯度门禁继续阻止发布。同后端 checkpoint 与 Graph/Eager 继续使用逐位一致性。跨后端验收应先统一数学契约，特别是 KDA 的短卷积、Q/K 归一化及 recurrent-state 精度。以固定输入的 FP64 算子参考为准，先报告误差、硬性错误和超差坐标，再对近零与其余梯度分别报告 AdamW 更新误差。跨块状态、封包边界、非有限值和路径回退保留独立硬性失败项。用固定的多种子、训练长度与模型宽度检查 1/2/4/20/100 步，单独验证 Loss、参数及优化器状态的差异是否累积。现有末端舍入对照已证明简单按 BF16 输出舍入不足以覆盖 FLA 的误差，现有证据不足以制定有保障的替代数值阈值。本轮提交实验与评审方案，任何验收策略变更仍需人工审批。
