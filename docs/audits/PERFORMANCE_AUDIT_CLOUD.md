# 云端性能、数值稳定性与冗余审计

本轮执行 Phase 0 和定向云端复测。基线为本地 `main` 的 `6c42df2` 及已经同步的工作区快照 `/hy-tmp/nanochat-acceptance-IPtSzi/code`。快照包含上一轮词表与 launcher 修复。本轮未修改运行代码或历史制品。云机为单卡 RTX 3090 24 GiB，驱动 570.195.03，PyTorch 2.9.1+cu128。新脚本与日志在 `/hy-tmp/nanochat-cloud-audit-wPwhaw`。[前轮性能与真实中文链路证据](PERFORMANCE_AUDIT.md)

## P0 复测

固定真实 LCCC 留出分片、BASE step 3 和 2,048 词表。模型 SHA256 为 `63f1809b3fe1557fc2a6b39635872c2a84c16d8be34dfaeb37c6295fb0b7bf7d`，分片 SHA256 为 `8e43a565c3bd7a75b0613d8dc3b9ed19d41e834d606c5336624e06fe5fe4ecdb`。分片含 332 篇文本，编码 26,553 token 花费 19.13 ms，解码 1.77 ms，Checkpoint 加载 1.37 s。均为小模型诊断数据。

| 项目 | 结果 |
| --- | --- |
| BF16 转换 | **确认有转换开销。** 4×128、两次累积的 forward/backward 中，`aten::_to_copy` 有 4 次事件的形状为 `2048×64`，累计 CPU 74.63 µs、GPU 12.10 µs。形状与 LM Head 权重一致，尚缺调用栈去区分其他同形状张量。头部参数与梯度为 FP32。整段前后向中位 41.99 ms，峰值 35,634,688 bytes。继续保留现有精度及 opt-in 缓存。 |
| BPB 性能回归 | **未确认稳定退化。** 顺序计时旧版 28.60、新版 33.27 ms。用同一固定批次、每次 4,096 输入槽位、5 对预热和 24 对交替测量，旧版墙钟中位 27.88、新版 28.29 ms，逐对差值中位为 −0.10 ms。CUDA event 中位为 27.85 与 28.26 ms，逐对差值同为约 −0.10 ms。全部结果 BPB 为 `3.156965521327636`。 |
| LM Head 梯度 NaN | **在已测条件下未复现。** FP32/BF16 各测 `full`、`chunked`、`chunked_valid_only`，真实文本短序列、两次微批累积下 LM Head 和全模型梯度均有限。1,024 长度下另测共享和独立头部的 FP32/BF16。正式 13,000 词表、大模型及长训条件仍未验证。 |
| 非连续 BPB | **历史缺陷已修复并通过回归。** `reshape(y.shape)` 兼容目标布局；`masked_fill` 将无有效字节位置排除，避免无效位置的 NaN/Inf 污染结果。 |
| 分布式输入槽位 | **历史缺陷已修复并通过 CPU Gloo 回归。** 对各 rank 的实际槽位求和，监督 token 及监督行单独统计。双卡 NCCL 尚未复测。 |

云端定向回归 **61 项通过、2 项跳过、38 个子测试通过**，耗时 56.83 秒。跳过项为环境缺少的原生 FA3 KV Cache 和 FA2 attention。运行证据在 `performance.json`、`long-grad.json`、`bpb-interleaved.json` 和 `regression.log`。

长序列诊断的四组 LM Head 梯度范数范围为 0.4971～0.7292。该次脚本的 BF16 缓存对照为关闭 38.10 ms、开启 39.67 ms，峰值均为 84,482,048 bytes。上一轮同口径测量中开启缓存较快，因此保留现有默认设置。

## 模块与调用路径

```text
数据获取 → 清洗与对话规范化 → Parquet / JSONL、Manifest 和泄漏审计
  → Tokenizer 训练或复用 → BASE/MID 文本 loader，或 SFT 消息掩码与 packing
  → GPT → LM Head 与 CE → 梯度归约和有限性检查 → Optimizer / LR
  → Checkpoint 保存与恢复 → BPB / CORE / 行为评测
  → 推理 Engine / KV Cache → 权重物化、导出与 HTTP 服务
```

| 模块 | 关键位置与范围 |
| --- | --- |
| 数据、Tokenizer、入口 | `data/acquisition`、`data/base`、`data/sft`、`data/rl`、`nanochat/data_quality`、`scripts/tokenizer`、`tasks/tokenizer`、`launchers`。保留来源哈希、正式词表校验和 train/val 承诺。当前仅已有 LCCC 样本完成训练链路。 |
| 训练与控制 | `scripts/base`、`scripts/mid`、`scripts/sft`、`scripts/preference`、`scripts/prm`、`scripts/rl`，以及 `nanochat/runtime/schedules.py`。保留 SFT 按全局有效 token 归一化及更新前非有限检查。现有 BASE/SFT 以 BPB 与 patience 早停；多任务 SFT 的分能力选模尚属缺口。 |
| 性能关键路径 | `nanochat/model/gpt_components.py`、`gpt_loss.py`、`gpt_optimizer.py`、`nanochat/runtime/checkpoint_manager.py`。应分别测 cast、投影、反传、梯度与优化器更新、数据等待及序列化，历史小规模恢复对照已覆盖部分训练路径。 |
| 评测、推理、部署 | `tasks/loss_eval.py`、`tasks/base`、`tasks/sft`、`chat/engine.py`、`chat/kv_cache.py`、`scripts/checkpoint`。BPB 使用本轮数值与布局回归，原有 KV、生成、权重导出/物化证据保留其原口径。服务并发及正式导出压测仍待覆盖。 |

## 冗余判断与后续验证

1. `scripts/evaluation/base_eval.py` 与 `scripts/data/build_rejection_distillation_sft.py` 是已有公开转发入口，保留。BASE、MID、SFT 中相似的早停与恢复代码各自绑定不同状态，候选抽取应先锁住调用方、保存格式与恢复行为。
2. 复用现有 BF16 缓存开关建立严格的固定配置 A/B。用算子栈区分 LM Head、Embedding 和梯度 cast，同时记录同步、吞吐与显存。现有结果不足以变更缓存默认值。BPB 继续保留正确性修复，优先观察正式规模重复计时。
3. 接到冻结的正式 Tokenizer、语料、3090 训练命令与预算后，再进行长时训练、Checkpoint 续训对照和生产性能基线。已知资产缺口见[生产验收报告](../../reports/acceptance/final_acceptance_report.md)。正式模型的 NaN 根因、长训稳定性和生产吞吐仍无结论。
