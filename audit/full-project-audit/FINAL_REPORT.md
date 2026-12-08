# 最终验收

| 编号 | 状态 | 依据和范围 |
| --- | --- | --- |
| T01 | BLOCKED | 计数可测，缓存从 100 次降到 25 次，峰值更高。CUPTI 转换时间不可用，无法确认所有分布式路径的必要转换 |
| T02 | PASS | CPU FP32、CUDA FP32 与 CUDA BF16 真实前向和训练 |
| T03 | PASS | 测到了有限梯度范数溢出，更新门禁覆盖裁剪和未裁剪路径 |
| T04 | PASS | 掩码和零权重的 LM Head weight/bias、hidden 参考测试通过，范围限已执行的 loss 实现 |
| T05 | PASS | FP32/BF16 的 4 种 PyTorch loss 路径均通过加权参考对照 |
| T06 | PASS | 连续、转置、permute 和切片 |
| T07 | PASS | 独立参考及真实数据 CLI |
| T08 | PASS | 双 Rank Gloo 归约与相同计分目标的参考值一致。生产 NCCL 未覆盖 |
| T09 | BLOCKED | 实际 slot 与计分统计已验证。真实语料在多 GPU 下的全局文档 ID、重复采样和遗漏未验证 |
| T10 | PASS | 线性／余弦端点、绝对 optimizer step、实际 CLI LR 序列 |
| T11 | PASS | patience/min_delta 集成断言，最终保留 step 2 |
| T12 | BLOCKED | 实际 Max Steps 生效；生产长程硬 Max Tokens 配置未验证 |
| T13 | PASS | 3 对比 1+2 步，FP32/BF16 各自逐位一致 |
| T14 | PASS | LCCC-base 小样本完成 BASE 真实训练、验证、恢复、BPB 和生成 |
| T15 | BLOCKED | 已建立 93 个入口清单，尚未逐一运行各入口功能路径 |
| T16 | BLOCKED | 所修核心路径已验证，未完成生产工作负载的全量重复计算检查 |
| T17 | BLOCKED | 静态候选已筛查，未完成全仓库运行期可达性验证 |
| T18 | BLOCKED | 小规模 A/B 有数据，CUPTI 和生产长程、多卡性能数据仍缺 |
| T19 | PASS | 已运行的 CPU/GPU 精度和恢复路径符合容差 |
| T20 | PASS | 最终全量回归 549 通过、5 跳过、102 子测试通过。CUDA 专用门禁 7 通过、2 跳过 |

修复通过小规模 BASE 路径验证，可用于扩大验证规模。当前证据不足以批准全量生产或多 GPU 训练。逐训练阶段、按入口验收以及完整生产性能矩阵仍需继续核实。
