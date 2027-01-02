# 优化顺序与验证门槛

排序综合实测热点、覆盖范围、迁移成本与正确性。GPU 数字仅适用于本轮 RTX 4060 Ti 合成负载。其他收益是定性预期，待 GPU 验证。生产启用前比较同输入、同初始权重、同工作量的多步轨迹及任务质量，并验证 checkpoint 恢复。

## BASE

| 顺序 | 优先级 | 项目与验收 |
|---|---|---|
| 1 | P0 | 对比 BF16 Math SDPA 与可用 Flash/efficient（G02）。按全窗、滑窗、packed、GQA 分组，检查梯度和学习曲线。 |
| 2 | P1 | 保住手工图收益（G07）。小模型 12.82→8.48 ms，157 replay。记录冷启动、offset 容量、回退与恢复。 |
| 3 | P1 | 从 optimizer hotspot 分离 kernel、cast 和 CPU 调度（G05/G18）。合并不影响数值与异常边界的统计，测多步轨迹。 |
| 4 | P1 | fused CE 按词表/序列/显存分档（G06）。本轮省约 31 MiB，墙钟均值略长。扩大可用 microbatch 后测有效 token/s。 |
| 5 | P1 | 校准真实 Parquet、packing、prefetch 与 H2D 流（G12）。从纯微基准推进到时间线交集和数据等待分位数。 |
| 6 | P2 | FP8 先定位 scale、cast、重排与实际 GEMM（G03/G14）。本轮 24.36 ms 高于 BF16 的 12.82 ms，按 Ada/Hopper 和矩阵尺寸重新筛选。 |
| 7 | P2 | ≥2 GPU 对照 custom DP、DDP、FSDP2（G09）。测有效吞吐、NCCL、尾延迟和每 rank 显存。 |
| 8 | P2 | 长文档或真实 MoE 上验证 GDN/KDA/DSA/QSA、grouped GEMM 和专家负载（G04/G08）。 |

## SFT

| 顺序 | 优先级 | 项目与验收 |
|---|---|---|
| 1 | P0 | 优先解决 packed attention（G02）。始终保留对话隔离，按真实对话长度测 FA2 varlen 和兼容 SDPA，记录 padding 与有效监督比例。 |
| 2 | P1 | 验证 compile 与 Inductor Graph 的稳定形状（G07）。连续小形状 14.41→8.68 ms；正式任务要量 packed offsets、graph skip 与重编译。 |
| 3 | P1 | 校准 sparse capacity（G16）。当前确认投影 512→128 和峰值下降，小幅墙钟变化需在真实语料复测。 |
| 4 | P1 | 验证数据 ring、同类长度 packing、拷贝重叠与标量读回合并（G12/G18）。报告空窗和 assistant tokens/s。 |
| 5 | P1 | 复用 BASE 分层执行策略（G04）。同 checkpoint 分别验证 packed、连续、有效 backward 和架构条件。 |
| 6 | P2 | 审核 Muon warm start 和 QKV 布局（G05/G11）；FP8 仅用于显式数值和吞吐试验。 |

## RL 与 RLVR

| 顺序 | 优先级 | 项目与验收 |
|---|---|---|
| 1 | P0 | RLVR 共享 prefill、按候选保存独立 RNG 的批量 KV（G01）。单候选替换本轮无收益，需真实 verifier 验证 on-policy、停止与工具轨迹。 |
| 2 | P0 | 默认 RL 减少多 pass 重复 prefill 和每 token 读回（G01）。比较相同种子和 action 预算，覆盖晚结束和工具强制 token。 |
| 3 | P1 | 适配 actor/old/reference 的有效 action 投影（G16）。RLVR PG 33.71→26.59 ms，显存 177.6→126.2 MiB；保持 mask、温度和 action 归一化。 |
| 4 | P1 | 单独 profile reward、verifier、advantage、old/reference、policy 与 optimizer（G18）。去除可合并读回前保留停止和非有限检测。 |
| 5 | P1 | 固定 policy 更新形状、逐 shape 记录 compile 和 replay（G07）。RL update 16.47→9.00 ms，真实阶段加上 rollout 再计吞吐。 |
| 6 | P2 | 仅在概率口径等价时复用旧策略 log-probability（G19）。top-k 采样分布与未截断训练 log-prob 分开检查。 |
| 7 | P2 | 验证多 GPU 分片、组提交顺序、policy version 和 rank 负载（G05/G09）。 |

## DPO

| 顺序 | 优先级 | 项目与验收 |
|---|---|---|
| 1 | P0 | 离线 dense pair batching（G17）。实测 32.85→51.94 pairs/s，policy/reference 各 2→1。验长度差、padding、精确 tie 和首次更新。 |
| 2 | P1 | 冻结 reference cache 或离线预计算（G17/G19）。量真实 reuse、命中率、容量和版本生命周期；现有实现与 batching 互斥。 |
| 3 | P1 | 量 completion ratio、CE 临时张量和 head 投影（G06/G15）。逐目标区分 DPO/KTO/ORPO/SimPO/IPO，明确参数旁路。 |
| 4 | P1 | 对同长度段验证 policy 图和 reference eager 的实际分界（G07）。DPO 256/224 已触发一次模型 forward 重编译。 |
| 5 | P2 | 研究共有前缀复用（G19）。需要证明位置、注意力、policy 参数梯度和 pair logits 等价。 |
| 6 | P2 | 正式数据上评估前取、日志与评估边界（G12/G18），按 profiling 改排优先级。 |

## CPT、Distill 及其他正式阶段

CPT/context 优先测 tokenized cache、长序列后端、域数据/replay 与 padding 的有效工作量。Distill 先拆解 teacher、student、LM head、KL 和 active-only，分别检验 top-k 截断目标和 teacher 固定参考。响应 CE 的 active 变体在当前形状未观察到加速。cold_start 可按响应 CE 测；joint/agent 需要采集服务快照、工具执行和 verifier，并绑定策略版本。
