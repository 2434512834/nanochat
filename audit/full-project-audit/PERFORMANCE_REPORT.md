# 性能回测

RTX 5060 Ti、PyTorch 2.9.1+cu128、BF16，固定 4 层、宽 512、GQA、词表 8192、B=2、T=128、累计 4 个 microbatch。各组预热 6 步、计时 18 步。测量包含 forward、backward、AdamW 更新和测量末尾 CUDA 同步。每步 1,024 tokens、8 samples。

| 代码和配置 | 每步 FP32→BF16 Linear 转换 | Step 中位 ms | Tokens/s | Samples/s | 分配显存峰值 MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 修复前，显式转换 | 100 | 183.91 | 5,568 | 43.50 | 405.33 |
| 修复后，显式转换 | 100 | 176.89 | 5,789 | 45.23 | 405.33 |
| 修复前，step-local autocast | 25 | 190.41 | 5,378 | 42.01 | 565.96 |
| 修复后，step-local autocast | 25 | 176.53 | 5,801 | 45.32 | 565.96 |

两次运行各自的缓存与显式转换 loss、梯度和更新参数最大绝对差为 0。缓存多用约 161 MiB 显存，当前配置未取得可确认的吞吐收益，保留已有实验开关。显式路径测得约 3.8% 的 step 中位时间下降，顺序运行单轮数据不足以归因为稳定整步提速。

未加权 full CE 路径消除了有效行 gather/scatter，梯度裁剪复用了 PyTorch 已计算的范数，避免在该路径额外扫描每个参数。全局加权分母路径增加一次有意义的判定，阻止无监督优化器更新。

CUPTI 返回 `CUPTI_ERROR_INVALID_DEVICE`，转换 GPU 时间和 kernel 活跃时间不可用，不能将 profiler 报出的 0 当作实际耗时。生产编译次数没有同口径测量。正式训练吞吐与多卡性能待验证。

## 单 microbatch 分段 A/B

相同模型、输入和 dtype，固定位置含 ignore index。每组预热 10 步、计时 24 步，以修复前、修复后、修复后、修复前的顺序运行。下表取两轮中位数的平均值，分段使用 CUDA Events，完整 step 使用 host 墙钟。RSS 含 Python、PyTorch 和 CUDA 运行时。

| 指标 | 修复前 | 修复后 |
| --- | ---: | ---: |
| Forward，ms | 15.43 | 11.34 |
| Backward，ms | 19.80 | 23.16 |
| Optimizer，ms | 11.81 | 9.98 |
| 完整 step，ms | 48.01 | 45.72 |
| GPU 分配峰值，MiB | 376.12 | 376.12 |
| CPU 进程峰值 RSS，MiB | 1684.77 | 1578.72 |
| CPU profiler 的 aten::nonzero，每步 | 2 | 0 |

四组最后的 loss 均为 0.0496214107。完整 step 范围分别为 42.01–54.00 ms 和 42.71–48.73 ms，存在时序波动。算子调用数下降可以确认，计时仅适用于该测试。原始数据见云端 `audit-stages.log`。
