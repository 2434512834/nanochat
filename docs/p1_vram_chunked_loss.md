# P1 分块损失初测

BF16 长序列额外配对实测，序列 2048、microbatch 2、每步 4096 token、120 步去掉前 20 步，其余沿用 P0。无分块为 188,870 tokens/s，峰值 allocated/reserved 为 476.29/572.00 MiB。512 token 分块为 179,863 tokens/s，峰值 318.02/412.00 MiB。两项峰值分别降低 33.23% 和 27.97%，吞吐为基线的 95.23%，本轮未通过 98% 门槛。两边正常退出并发布最终 checkpoint。日志 `outputs/p1-context2048-0.n40eMG/train.log` 和 `outputs/p1-context2048-512.kMoZVy/train.log`。

Apple CCE 完整训练试验入口为 `scripts/p1_cce_train.py`。BF16 使用 P0 图配置时第 3 步 CUDA Graph capture 失败，日志 `outputs/p1-cce-bf16.Gto2sE/train.log`。随后显式关闭 CUDA Graph、projection compile、RMSNorm compile 做配对，两边均完成 120 步。原生为 43,280 tokens/s（100 步）、136.62 / 166.00 MiB，Apple CCE 为 30,504 tokens/s（95 步）、139.17 / 198.00 MiB。Apple CCE 吞吐约为对照的 70.48%，两项峰值均增加。日志 `outputs/p1-nograph-base_train.yWl5l4/train.log` 与 `outputs/p1-nograph-p1_cce_train.wDFXW3/train.log`。此入口为实验用，未纳入正式配置。FP16 完整实验、BPB 与续训仍为 NOT RUN。

Apple CCE 25.1.1 算子微基准已完成，脚本 `scripts/p1_cce_probe.py`，日志 `outputs/p1-cce-probe.log`。P0 的 LM Head 形状，固定随机输入，每轮 10 次预热和 100 次前向与反向，原生、Apple、Apple、原生顺序串行测量。BF16 原生 0.617 / 0.673 ms，Apple 3.204 / 1.310 ms。FP16 原生 0.752 / 1.284 ms，Apple 2.404 / 1.776 ms。两种精度的峰值 allocated 相对步前增量均从原生 28.01 MiB 降至 Apple 12.25 MiB。该结果限于损失算子；完整训练吞吐与显存仍为 NOT RUN，不能据此判定通过 P1。

Apple CCE 25.1.1 已在 WSL CUDA 单独验证，依赖安装在 `outputs/p1-cce-dependency`，项目环境与锁文件未变。随机固定种子 42，512 token、隐藏维 256、词表 8192，每三个标签忽略一个，softcap 15，关闭梯度过滤。与显式低精度投影和 FP32 Softcap CE 比较，BF16 loss 为 20.627708 / 20.626583，输入和权重梯度最大绝对差分别为 1.22e-4、6.10e-5。FP16 loss 为 20.617121 / 20.617155，两类梯度最大绝对差为 6.87e-5、7.63e-6。该结果验证算子可运行并量化了舍入差异。Apple CCE 完整训练、吞吐、显存、全忽略归约和恢复仍为 NOT RUN。

追加全忽略标签测试。按 nanochat 语义，三种归约都返回零，输入与 LM Head 的梯度为零。FP16 和 BF16 专项共 12 项在 WSL CUDA 通过。Apple CCE 的公开接口包含 `softcap`、`ignore_index` 和梯度过滤配置。候选接入需显式使用 softcap 15、ignore index −1 并关闭梯度过滤，再验证投影舍入差异和全忽略标签的归约。Apple CCE 实际运行状态为 NOT RUN。[Apple CCE 接口源码](https://github.com/apple-aiml-research/ml-cross-entropy/blob/main/cut_cross_entropy/linear_cross_entropy.py)

现有 `projected_loss` 按 token 行分块，并通过 activation checkpoint 在反向重算。当前 `softcap_ce` 路径先生成完整投影，再融合 Softcap 与 CE，并保留 FP32 logits 梯度。P1 拟把卷入反向的投影和 Softcap CE 限定在单个分块，保留 `15*tanh(logits/15)`、ignore index −1 和归约语义。先验证输入与 LM Head 梯度，再测吞吐、显存和续训。

现有路径实测 `--loss-chunk-size=128`，BF16，沿用 P0 的模型和 120 步计划。后 100 步吞吐 54,739 tokens/s，allocated 峰值 158.00 MiB，reserved 峰值 262.00 MiB。P0 BF16 中位数为 56,291 tokens/s，峰值为 166.07 / 258.00 MiB。本轮吞吐为基线的 97.24%，allocated 降 4.86%，reserved 增 1.55%。单轮吞吐差需配对复测。原始日志 `outputs/p1-chunk128.isjnOd/train.log`。

专项梯度与损失回归在 WSL CUDA 实测 33 通过。新增测试覆盖 FP16 和 BF16 的分块 Softcap loss、输入梯度、共享 LM Head 权重梯度、忽略标签及三种归约。P1 尚未通过，BPB、续训及 FP16 完整训练实验仍为 NOT RUN。

BF16 追加串行配对实测。两个进程均执行同配置 120 步，取后 100 步。无分块测得 57,362 tokens/s、166.07 MiB allocated、258.00 MiB reserved。256 token 分块测得 53,711 tokens/s、161.94 MiB allocated、262.00 MiB reserved。分块吞吐为配对基线的 93.64%，allocated 降 2.49%，reserved 增 1.55%。两个进程均正常退出并保存最终 checkpoint。日志为 `outputs/p1-pair-0.vSHHBW/train.log` 和 `outputs/p1-pair-256.JZrgpN/train.log`。256 token 分块未达到吞吐门槛，P1 尚未通过。
