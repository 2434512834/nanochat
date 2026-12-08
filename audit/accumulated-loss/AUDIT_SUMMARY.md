# 优化器更新前累计 Loss 审计

按用户附件的维度，从当前工作树的训练保护路径复现。代码基线为 codex/distributed-audit 的 15d6e4b。GitHub main 的已知基线为 a09a2ce，两者通过独立分支保留此前修复。没有提交、创建分支或推送。本地 scaling 相关并行改动不属于本次审计，也未同步至云端。

| ID | 优先级 | 发现 | 处理 |
| --- | --- | --- | --- |
| LOSS-AGG-01 | P1 | 即使每次 microbatch Loss 有限、梯度有限，FP32 本地累计或跨 Rank SUM 仍可能产生 Inf。Base 的共享归约返回 Inf 与 False，MID/SFT 在原路径未把聚合值合入异常门禁。 | Base 的共享归约在结果上检查有限性；MID/SFT 将最终聚合 Loss 的有限性并入现有的跨 Rank 更新门禁。保留原有目标与归约数学。 |
| MID-SYNC-01 | P2 | MID 在每个 CUDA microbatch 通过 Python bool 检查 Tensor。 | 检查未屏蔽累计和归约后的最终均值，沿用既有 optimizer step 门禁。NaN 或 Inf 会通过这些加法传播，检查最终均值同时覆盖单批非有限值和累计溢出。 |
| SFT-CLIP-01 | P2 | 开启裁剪的 SFT 对梯度做逐元素扫描，再计算裁剪范数。 | 用现有 clip_grad_norm_and_check_ 复用裁剪前范数，保留全 Rank 一致退出和无裁剪扫描路径。 |

## 复现方式

单个 FP32 microbatch 的 Loss 设为 2e38，两个有限值先累加再归一化，累加结果为 Inf。旧共享门禁返回 (tensor(inf), False)。附件的 1e38 + 1e38 尚低于 FP32 上限，实际复现使用 2e38。注入使用 detached 常量，因此正常数据的 backward 梯度不因注入而变。真实 CLI 回放在第二次更新的两个 microbatch 注入，使用 AdamW 调用探针判断是否跨过更新门禁，并检查上一个已提交的 checkpoint。

[Gloo 回归](../../tests/training/test_accumulated_loss_guard.py) 单独检查两个各自有限的 Rank 在 SUM 后溢出时全部得到异常标记；也覆盖只有一个 Rank 异常的标记传播与正常通过。共享路径覆盖 CPU/CUDA、FP32/BF16 输入。SFT 裁剪的 pre-clip norm 门禁沿用现有范数溢出回归。

## 云端范围

原始 LCCC-base 在 /hy-tmp/nanochat-branch-review/corpus/，包含 train.gz、valid.gz、test.gz。已审计 Parquet 在 /hy-tmp/nanochat-branch-review/round5-base/corpus/。本轮继续用 128/64/24 条独立切片和 13,000 BPE，运行目录为 /hy-tmp/nanochat-branch-review/audit-round9-final。服务器 RTX 5060 Ti 16 GiB、PyTorch 2.9.1+cu128。

此前双 Rank Gloo 按物理行号已验证当前等长补齐数据流可重复读取。现有 BPB 以固定 token slots 抽样，不能作为全集无重复的证明。此次尚未引入完整唯一 ID 评测模式。DPO 日志标量提取、RM/PRM 梯度扫描、BF16 缓存与 CUDA 内核级耗时以及 RTX 3090、原生 FA2/FA3、NCCL、完整长程训练仍待独立验收。此前 audit-next 的 Base 硬 token cap 提交单独保留，未并入当前工作树。

## 实际训练结果

CPU FP32 和 CUDA BF16 各对 Base、MID、SFT 做了实际 optimizer-step 故障注入，共 6 个条件。旧版六次都到达第二次 AdamW 调用探针；修复版六次均在调用前以该阶段的非有限 Loss/梯度异常停止。第一次 checkpoint 仍存在，第二次未发布。详见 round9-oldv2-inject.log 与 round9-newv2-inject.log。

正常 LCCC-base 对照中，CPU FP32、CUDA FP32、CUDA BF16 的 Base 连续 3 步与中断后 1+2 步均逐位一致。CUDA BF16 的 Base → MID → SFT 继承和 MID/SFT 的 1+2 恢复也通过，启用梯度裁剪，MID 和 SFT 最终验证 BPB 分别为 3.681539314 和 5.731492905。四份当前源码/测试文件的 LF 归一化 SHA256 均与云端运行副本相同。

MID 终版在不带掩码的累计及跨 Rank 求和之后检查有限性。NaN/Inf 传播至最终均值，因此省去逐 microbatch 的逐次状态检查。该版本重新执行六组故障注入及续训，证据为 round9-final-inject.log 和 round9-final-stages.log。终版 MID 的归一化文件摘要为 e3584dccf277676057ab0d545da183ba0afda6ad8293a237f9748aaac8448562。

## 终版测试和性能

终版全量 pytest 为 588 passed、2 skipped、102 subtests passed，耗时 265.70 秒，退出码 0。跳过项为当前设备/镜像无法运行的原生 FA2/FA3 用例。日志及 JUnit XML 为 round9-final-tests.log / round9-final-tests.xml。

固定 8 个 LCCC microbatch 的 CUDA BF16 小样本 A/B 与 B/A 中，MID 标量读回 8→1，isfinite 8→1；SFT 裁剪段标量读回 2→1，isfinite 23→1。两次正反顺序对照中，正常权重更新的最大绝对差均为 0。SFT 步耗时中位数为 188.15→180.49 ms 与 186.00→182.85 ms。MID 的 B/A 对照为旧 177.38 ms，终版约 178 ms 量级，未据此声称生产吞吐增长。脚本与原始测量为 round9_perf_final.py、round9-final-perf.log 和 round9-final-perf-reverse.log。
