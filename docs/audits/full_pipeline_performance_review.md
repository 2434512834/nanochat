# NanoChat 全链路性能审核

## 审核范围与证据

GitHub `main` 在本轮核对时为 `6c42df2828f9131c2debaae5b930abc592a1960b`。已读取该分支的 GPT 组件、Loss、优化器及推理基准入口。本地 checkout 基线一致，还有未提交的工作区改动。本次为任务书的第一阶段，运行代码未改动。[GitHub 提交](https://github.com/2434512834/nanochat/commit/6c42df2828f9131c2debaae5b930abc592a1960b)

RTX 3090 云机的原 SSH 地址未能通过 SSH 握手，本轮没有上传或执行新云端基准。以下量化数据来自前次云端诊断，配置为 RTX 3090 24 GiB、驱动 570.195.03、PyTorch 2.9.1+cu128、真实 LCCC 验证分片、2,048 词表小模型；证据留在 `/hy-tmp/nanochat-cloud-audit-wPwhaw` 和 `/hy-tmp/nanochat-smoke-6c42df2`。固定模型与数据摘要、原始日志和实测范围见前轮报告。[前轮量化云端报告](PERFORMANCE_AUDIT_CLOUD.md) [历史训练和推理基线](PERFORMANCE_AUDIT.md)

## 确认问题与瓶颈证据

| 优先级 | 发现 | 证据与影响 | 改动建议及验收 |
| --- | --- | --- | --- |
| P1 | 推理基准把整批耗时标为请求延迟。 | `benchmark_variant` 将每次 `run_call` 的整个 batch 墙钟时间写入 `request_latency_p50_sec` 和 `request_latency_p95_sec`。连续引擎另有 `stream_request_latency_p95_sec`，取自真正的请求完成事件。无 GPU 的确定性复核中，两请求分别在 1 s、3 s 完成且整批耗时 4 s，报告的两个 P95 分别为 4.0 s 和 2.9 s。该结果证明字段语义差异，与实际生产延迟无关。 | 给批调用耗时明确命名；逐请求指标来自完成事件，采集不到时表达缺失。保留旧字段的迁移说明并冻结解析器兼容性。先用固定事件回归，再用同模型、同并发、同输出长度验证报告。修改不涉及权重、采样、KV 或训练恢复。[位置](../../tasks/runtime_bench.py#L220) |
| P1 | 部分训练 A/B 的计时边界不含优化器更新。 | `base_optimization_ab` 的计时函数包含清梯度、前向、CE 和反向；`bf16_linear_ab` 的步骤包含 `optimizer.step()`。前者无法用作完整更新步骤的吞吐证据。 | 分别报告 forward/backward 基准和完整更新基准。固定 AdamW/Muon、累积次数和批数据再比较。保留原 A/B 用作数值及算子对照。[前反传基准](../../scripts/base/base_optimization_ab.py#L249) [含优化器基准](../../scripts/base/bf16_linear_ab.py#L46) |
| P2 | BF16 dtype 转换有可测开销，缓存收益不稳定。 | 历史 4×128、两次累积测到 4 个 LM Head 权重同形状的 `_to_copy` 事件，累计 GPU 12.10 µs。现有记录未将这些事件全部归因到 LM Head。缓存开关两轮测量的方向相反。 | 先用调用栈拆分 cast 来源，固定 optimizer 更新边界并交替顺序多轮运行。保留 FP32 master weights 和当前缓存默认值。[模型组件](../../nanochat/model/gpt_components.py#L16) |
| 待测 | 完整训练的实际瓶颈排名未建立。 | 按现有小模型证据能量化局部转换、BPB 和少量训练 step 数据等待，不能按生产影响排序。 | 同一冻结配置下用 CUDA Event 分开测 Attention、LM Head/Loss、backward、optimizer、数据等待和 Checkpoint。单独记录同步与序列化，并给出多次中位数和离散程度。 |

## 各环节结论

| 环节 | 当前判断 |
| --- | --- |
| 模型前向和 Attention | 已有 Dense GPT 与 SDPA 小规模训练和推理实测。原生 FA2/FA3 回归在旧云环境跳过，未获得生产序列长度的算子占比。 |
| LM Head、Loss、反向 | 已有真实文本 2,048 词表的短序列和 1,024 序列 FP32/BF16 对照，覆盖两次累积及共享/独立权重。NaN 在这些条件下未复现，尚未找到根因或排除正式词表长训风险。 |
| 优化器、显存与利用率 | 已有一次更新及恢复路径验证。小规模峰值只代表该配置，缺持续显存曲线、SM/显存利用率和 Tensor Core 指标。是否泄漏或充分利用 GPU 尚无结论。 |
| 数据加载 | 历史 BASE 末两步约 0.87/1.03 ms 数据等待，对应计算区间 29.19/23.47 ms。该小批次观测没有定位为瓶颈；生产分片读取、tokenization 与预取需要单独 A/B。 |
| Checkpoint 与长训 | CUDA BASE 短程中断恢复曾与连续训练的权重及优化器状态逐元素一致；小模型末次保存约 0.08 s。正式预算、多次保存的吞吐影响和长时运行稳定性尚未验证。 |
| BPB | 24 对交替计时逐对差值中位约 −0.10 ms，新旧数值完全相同。非连续输入及跨 rank 实际槽位已通过针对性回归，未确认稳定退化。 |
| `torch.compile` | 缺同配置 cold start、warmup、稳态与重编译频率对照，不能判断正式运行收益。 |
| 生产推理 | 已有小模型 batch 1/4 生成基线和 KV 正确性证据。请求分位数与批调用需分开，稳定 TTFT、TPOT、排队、显存与长输出并发仍待生产口径验收。 |

## 后续执行顺序

1. 故障复查时恢复可用 RTX 3090 SSH 会话，记录远端 HEAD、补丁指纹、GPU 驱动和依赖。使用独立运行目录保留基线和修复制品。
2. 先验证批延迟命名和完整训练步基准边界。两项都属于测量口径，修复独立验证，避免把报表修正计作吞吐提升。
3. 用冻结的正式 13,000 Tokenizer、语料和 Checkpoint，分别跑短程、中程、长时压力测试，采集数值、吞吐、显存曲线与恢复证据。正式资产状态见[生产验收报告](../../reports/acceptance/final_acceptance_report.md)。
4. 对确认的热点逐项进行 A/B，包括 BF16 转换、数据预取、compile 与推理调度。只有测得稳定差异且恢复、数值和输出通过回归，才调整默认实现。

本轮检查命令包括 `git rev-parse HEAD`、GitHub `main` 源码读取、`ssh -p 55274` 握手检查和确定性计时样本复核。已有云端 61 项通过、2 项跳过和 38 个子测试属于前次运行。当前训练系统具备短程训练与恢复证据，正式长训和生产推理验收仍待完成。
