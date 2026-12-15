# 云端技术验收

**CONDITIONAL_PASS**。单卡验证配置为两层 Dense GPT、宽度 128、GQA 4:2、ReLU²、上下文 256、词表 1,024、BF16、SDPA。固定随机种子并启用 CUDA 确定性执行。两个训练阶段分别比较连续 4 步与第 2 步重启后的 2 步。

| 门禁 | 证据与结论 |
| --- | --- |
| G0 源码 | 起始工作区干净，基线和最终源码独立存放。原始 247 个文件 SHA-256 逐个记录，最终源码逐文件校验通过。 |
| G1 分词器 | 从 train 抽 160,000 字符和 2,029 个文档，按同一采样流复用验证。词表 1,024，9 个特殊 ID，11 种内容单条与批量往返一致。 |
| G2 模型 | CUDA 的 GQA BF16 训练、文档隔离、Dense 权重布局、RoPE、LM Head 和 KV 对照通过。 |
| G3 Base | 连续与恢复都完成 4 次更新。最低验证 BPB 3.785127，独立 test BPB 3.613229，评分 1,404 字节。 |
| G4 SFT | 连续与恢复都完成 4 次更新。验证 BPB 3.728964，258 个监督目标，test BPB 3.917316，204 个监督目标。 |
| G5 Checkpoint | 第 2、4 步的权重和优化器逐位一致，保存的 RNG、数据游标和 packer 状态一致。逐步 loss 和实际各组 LR 一致。 |
| G6 推理 | SDPA BF16 运行 12 次 cached decode。对照完整上下文最大 logits 差为 0，末尾 cache position 为 29，逐步 argmax 及有效 K/V 均通过比较。 |
| G7 数值 | CPU/CUDA FP32、CUDA BF16 精度专项通过。真实 CUDA FP16 完成两步，保存的模型权重无非有限值，溢出 0 次。 |
| G8 回归 | 最终源码 1,045 项通过，0 失败，37 项跳过。4 项 opt-in 另跑通过。 |

## 全量数据

全量 LCCC-Base 转换采用验证、测试、训练的优先顺序保留同一归一化样本。发现并移除 **1,063** 条重复记录，其中 **3** 条跨划分。转换后 train **6,819,450**、val **19,996**、test **9,997**，`data.cli verify --reject-cross-split` 通过。SHA-256、分片和审计文件核对通过。GPU smoke 从原始三套划分分别选 4,096、256、256 条做独立小样本。

## 4 步训练与恢复

| 步 | Base 有效目标 | Base loss 和（nats） | SFT 有效目标 | SFT loss 和（nats） |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 505 | 3500.489380 | 99 | 685.305664 |
| 2 | 488 | 3381.401001 | 208 | 1439.642334 |
| 3 | 508 | 3517.819336 | 237 | 1639.670044 |
| 4 | 499 | 3454.245972 | 236 | 1632.544434 |

Base 在第 2 步收到 SIGTERM 后走真实保存路径，SFT 在第 2 步提交 checkpoint 后注入进程退出。两阶段各 11 个 optimizer 参数组的实际 LR、对应 NLL、有效目标和比较结果保存于 [metrics.json](metrics.json) 的 `trajectory`。

## 中文推理

固定的 15 道开发题包含复制、提取、算术和多轮承接。gold-history 和 self-history 均为 **0/15**。自然生成在短验收中达到长度上限。用同一模型的真实前向和受控 EOS logit 验证停止路径，Engine 在第 1 步以 `eos` 结束。

| 专项 | 参考 | 实际输出 | 终止 |
| --- | --- | --- | --- |
| 数字复制 | 007314 | 你们 最近 学车 忙 着 鸡汤处 | length |
| 数字反转 | 14027 | 你们 最近 学车 忙 着 鸡汤处 | length |
| 数字提取 | 31 | 你们 最近 学车 忙 着 鸡汤处 | length |
| 简单加法 | 43 | 你们 最近 学车 忙 着 鸡汤处 | length |

所有实验都在 `/hy-tmp/nanochat-audit-20261215-b7ceb47` 独立执行。正式质量、长程收敛、多 GPU 和正式 RL 的证据范围见 [16_RESIDUAL_RISKS.md](16_RESIDUAL_RISKS.md)。

## 仓库 GPU 验收入口

`runs/acceptance.sh --gpu` 在最终源码上退出码 **0**。保留预设的 13,000 词表和 512 上下文，使用真实 LCCC 子集完成 Base 3 步、独立 Base test BPB 3.799256、SFT 2 步、固定题评测、Checkpoint 验收和 `chat_cli` 实际推理。SFT test assistant BPB 为 3.7498。发布了 `resumable=true`、`inferable=true` 的技术结果。开发集依然为 0/15，未开启 sealed 质量门禁。

准备过程中先纠正了 1,024 词表的验收配置，再为离线 `tok_eval` 预取 GPT-2 和 cl100k 比较词表，然后用同一支持的配置续跑。三个尝试的 JSON 和最终 `acceptance.json` 均保留。
