# 按显卡型号选择训练配置

在 Linux 或 WSL 的训练环境里，将 `--gpu-model` 加到现有命令。省略时等同于
`--gpu-model auto`。该参数核对当前进程绑定的显卡，不切换设备。如需指定物理卡，
先用 `CUDA_VISIBLE_DEVICES` 或现有启动器选择。如果指定型号与设备不一致，训练会报错。
4060 Ti 归入 4060 配置。未列出的设备没有专属配置，七项开关默认关闭。

```bash
python -m scripts.base_train --gpu-model 4090 --experts 4 --expert-top-k 2
python -m scripts.base_train --gpu-model A800 --experts 4 --expert-top-k 2
python -m scripts.base_train --gpu-model H100 --device-batch-size 8
```

以上示例使用当前项目默认数据和训练计划。也可在已有命令末尾只追加型号参数。
型号大小写、全角 H１００ 和带空格的 "RTX 4090" 均可识别。

| 场景 | 型号 | SM | 新单卡预训练微批上限 | 自动注意力优先项 | 稠密 FP8 可申请 |
|---|---|---|---:|---|---|
| 实验 | 4060 / 4060 Ti | 8.9 | 4 | FA2 | 是 |
| 实验 | 3090 | 8.6 | 4 | FA2 | 否 |
| 实验 | 4090 | 8.9 | 8 | FA2 | 是 |
| 实验 | 5090 | 12.0 | 8 | SDPA | 是 |
| 正式 | A100 | 8.0 | 16 | FA2 | 否 |
| 正式 | A800 | 8.0 | 16 | FA2 | 否 |
| 正式 | H100 | 9.0 | 16 | 独立文档 FA2，兼容连续序列 FA3 | 是 |

表中微批是起始策略，未根据显存容量保证可用。显式 `--device-batch-size`、
恢复训练时保存的微批和分布式批量计划优先。新单卡预训练会按总 token 预算向下选可整除的微批，
通过梯度累积保持每次更新的 token 数。只在 4060 Ti 上做过真实 GPU 验证。

## BASE 训练

默认精度沿用项目的自动 BF16 策略，可用 `--compute-dtype` 覆盖。FP8 改变训练精度，
只接受显式 `--fp8`，要求稠密模型并通过项目数值预检，使用原有非捕获路径。
显式注意力后端和续训已保存的后端优先。5090 使用 SDPA，避免调用当前只接受 SM 8/9 的外部后端。
H100 的 FA3 还要求 BF16、完整连续序列、非 MLA、头维度 8 对齐和 kernels 包。
独立文档保持隔离。自动模式下未安装 flash_attn 时可选 SDPA，实际内核预检失败会报告错误。

以下七项只接受 `on` 和 `off`。未指定的开关取对应型号文件的
`optimizations`，例如 [4060 配置](../../nanochat/gpu_profiles/gpu_4060.py)。
A100/A800 共用 SM80 策略，融合损失、图捕获、投影和 RMSNorm 局部编译默认关闭。
显式请求不兼容的开关会报错。BASE 续训优先恢复已保存的有效开关。稠密模型省略专家相关的三项，
显式要求专家优化会报错。BASE 使用显式命令行开关覆盖型号文件，
旧的 NANOCHAT_MOE_GROUPED、NANOCHAT_MOE_FUSED、NANOCHAT_FUSED_CE 和
NANOCHAT_CUDA_GRAPH 环境变量不再控制这个入口。显卡型号识别和训练精度选择保持独立。

| 参数 | 独立实现与用途 |
|---|---|
| --grouped-gemm | [专家矩阵乘法](../../nanochat/training_routes/grouped_linear.py) |
| --moe-fusion | [ReLU² 与专家合并](../../nanochat/training_routes/moe_fusion.py) |
| --tune-gemm | [单卡训练前对比分块](../../nanochat/gpu_profiles/tiles.py) |
| --fused-ce | [融合损失](../../nanochat/training_routes/softcap_ce.py) |
| --cuda-graph | [预热、捕获前后向与梯度累积](../../nanochat/gpu_profiles/graph.py) |
| --compile-projection | [局部编译 QKV 投影、RoPE 和 QK 归一化](../../nanochat/gpu_profiles/projection.py) |
| --compile-rmsnorm | [局部编译主干 RMSNorm](../../nanochat/gpu_profiles/rmsnorm.py) |

局部编译仅用于兼容的单卡图训练。图外保留 Muon + AdamW、路由汇总和学习率调度。
图捕获需要至少四个训练微批次，包括三个预热微批次。形状、归一化分母或文档边界数量
超出捕获条件时会报错。若要使用非图路径，例如 FP8、分布式或短任务，请同时传入
`--cuda-graph off --compile-projection off --compile-rmsnorm off`。
多卡 MoE 另需 `--tune-gemm off`。共享专家、Top-K 大于 2 或专家输入宽度超过 8192 时，
必须指定 `--moe-fusion off`。若要关闭分组路径，需同时关闭依赖项
`--grouped-gemm off --moe-fusion off --tune-gemm off` 以及图路径。

### 后训练阶段

SFT、CPT（含中训）、蒸馏、偏好训练、RL、RLVR 和 Agent 训练默认使用
`--cuda-graph on`。单卡 CUDA 训练通过 [训练入口封装](../../nanochat/gpu_profiles/stage_graph.py)
调用 `torch.compile(mode="reduce-overhead")`，由 PyTorch 对可捕获的前向和反向计算使用图重放。
DSA 索引器只编译打分和 KL 损失。采样、验证、优化器更新和 CPU 奖励头拟合保持原执行方式。
多进程训练、专家并行和跨卡 FFN 分片跳过此优化。

不同长度可能触发重新编译，短任务或长度频繁变化的任务可传 `--cuda-graph off`。
开启开关不保证每个算子都能重放。预训练仍使用上面的独立捕获逻辑及开关组合。
复用现有 `--recompute` 和 `--loss-chunk-size` 控制显存，不主动改变用户的重计算语义。
模型结构、专家数、Top-K、词表和检查点参数名均不随显卡改变。

分组矩阵调优在捕获前按专家形状执行，最多采样 4096 行，使用独立随机数生成器。
测试前向和输入梯度，通过与 64×64 结果的容差比较后，只有中位用时至少缩短 3% 才切换。
当预估临时内存超过 384 MiB 或空闲显存的四分之一、或不足两种候选通过校验时，
开启调优会报错。若要直接用固定的 64×64，指定 `--tune-gemm off`。
调优不针对权重梯度。启动日志和 checkpoint 的 user_config.gpu_optimization 包含七项最终开关、实际型号、
后端、微批、分块计时、兼容专家层数及图捕获策略。首次回放会单独打印成功日志。

SFT、chat_rl 和 stage_train 接受相同的型号参数并选择兼容注意力后端；
post_train 核对设备，并在 5090 上默认选 SDPA。它们保留原来的动态训练循环。
多卡没有启用单卡专用图捕获、分块探测或自动微批调整。

## 复现对照

```bash
OMP_NUM_THREADS=2 python -m scripts.bench_gpu_ablation \
  --cases default profile default profile default profile \
  --steps 8 --rounds 5 --output gpu_profile.csv
```

default 是先前基准中的固定 FA2、微批 4、固定分块，profile 是新策略。
5090 的旧 FA2 基线不兼容，可单测 `--cases profile`。
输出路径必须是新文件。[4060 Ti 原始数据](../gpu_profile_4060ti.csv) 使用 4 层、
4 专家 Top-2、BF16、独立文档、合成输入、每步 8192 个 token 和 Muon + AdamW。
每个配置预热一轮，取五轮的中位数，再取三次交替运行的中位数。吞吐不含数据加载、
首次编译、调优与捕获时间，不能代替真实语料的收敛评估。

## A100 / A800 shared launcher and profile

多卡 BASE 仍使用独立的 MHA/FA2 配方。融合损失默认关闭，显式 FUSED_CE=on 可做试验。

Use `bash runs/ampere.sh a100 --plan --no-teacher` or `bash runs/ampere.sh a800 --plan --no-teacher`
for the single-card text plan. See the [Ampere commands](A800_OPTIMIZATION.md) and [A800 measurements](../../实验报告/训练性能与显存/A800_VALIDATION_REPORT.md).
Both card identities use the same SM80 operator policy in `ampere_sm80.py`. Device
identity is still checked before a live run. Multi-GPU communication tuning is
separate and must be measured on the target topology. This shared policy has not
been benchmarked on both cards in this change.
