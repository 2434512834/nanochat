# P0 显存基准初测

FP16 续训复测通过。两个独立连续重复跑在第 60、120 步的模型与优化器状态逐项相同。将其中 `p0-repeat-float16.Kud2fo` 的第 60 步 checkpoint 复制到 `outputs/p0-fp16-restore-repeat.lE1bSe` 后，恢复至第 120 步并正常保存，最终 `model_state_dict` 和 `optimizer_state_dict` 与连续运行逐项完全相同。原首跑和其恢复分支的差异仍保留在报告中。原首跑在第 60 步已与两个独立重复跑不同，说明跨进程差异也曾在连续运行中出现。该观察没有解释原首跑与其恢复分支为何不同。后续吞吐验收使用同精度配对多轮测试，保留各轮原始值。

同配置独立重复跑已完成。每进程 120 步，稳态窗口 100 步。新增四轮串行顺序为 FP16、BF16、BF16、FP16，均正常退出。加上原首轮后的结果如下。

| 精度 | 三轮 Tokens/s | 中位数 | 极差 / 中位数 | Peak Allocated / Reserved |
| --- | --- | ---: | ---: | --- |
| FP16 | 21,220 / 21,937 / 23,044 | 21,937 | 8.31% | 182.07 / 278.00 MiB |
| BF16 | 56,291 / 55,196 / 56,797 | 56,291 | 2.84% | 166.07 / 258.00 MiB |

新增日志为 `outputs/p0-repeat-float16.Kud2fo/train.log`、`outputs/p0-repeat-bfloat16.w0fDMa/train.log`、`outputs/p0-repeat-bfloat16.PQWg11/train.log` 和 `outputs/p0-repeat-float16.V3LrmI/train.log`。显存峰值在各自三轮中一致。两种精度的吞吐极差均超过 2%，因此单轮对比无法可靠区分 98% 吞吐门槛附近的候选项。FP16 精确续训差异仍未解决，P0 尚未通过。

步内显存诊断使用 `python -m scripts.p0_step_memory`，沿用长跑的模型与批次配置，运行 25 步。以每步同步后的起始 allocated 为基线，重置 CUDA 峰值计数器，并在优化器更新结束、清理梯度之前读取峰值。第 20–24 步的五次测量分别一致，BF16 步内增量 35.00 MiB，FP16 45.00 MiB。增量包含步内新分配的梯度、激活和工作区，已在步前常驻的 CUDA Graph 池计入基线。仅工作区或仅激活的独立峰值未分项。诊断启用了同步和 Python 跟踪，吞吐继续采用无诊断长跑数据。两次诊断退出码均为 0，日志分别在 `outputs/p0-memory-bfloat16.PlnUQ5/train.log` 和 `outputs/p0-memory-float16.64uPHs/train.log`。以下初测表中的临时显存 NOT RUN 仅适用于对应的初测。

FP16 精确续训复核：独立加载第 120 步 `model_state_dict` 后，31 个张量中有 30 个逐元素比较不相等。最大绝对差为 `transformer.wte.weight` 的 0.07814060，次大为第 3 层 attention 输出投影的 0.00007583。按日志六位小数比较，从恢复起点第 60 步到第 76 步的 loss 完全相同，第 77 步首次出现差异（3.792918 与 3.792919）。日志精度无法确定张量首次出现差异的步骤。FP16 精确续训未通过，根因未确认。

FP16 恢复实测：将第 60 步 checkpoint 复制到 `outputs/p0-fp16-restore.YHIdIj`，沿用原 120 步计划，进程正常退出并发布第 120 步 checkpoint。与连续训练的第 120 步文件递归比较（忽略 checkpoint ID），模型和优化器文件内容均未达到完全一致；尚未定位张量差异与幅度，不能宣称精确续训通过。恢复段吞吐 45,020 tokens/s（49 步），与此前 21,220 tokens/s 的完整基准测量窗口不同，不能用于吞吐验收。峰值临时显存仍为 NOT RUN。

FP16 配对长跑完成 120 次更新，排除前 20 步。稳态 21,220 tokens/s，24.13 ms/步，峰值 allocated 182.07 MiB、reserved 278.00 MiB。首次更新后参数、梯度及优化器状态分别为 28.00、28.00、44.05 MiB。原始日志见 `outputs/p0-fp16.hHExnY/train.log`。进程退出码为 0，第 120 步 checkpoint 已发布。后文 BF16 长跑记录中的 FP16 长跑 NOT RUN 状态由本条更新。

BF16 长跑基准已完成 120 次更新，前 20 步预热。随后 100 步测得 56,291 tokens/s，平均 9.10 ms/步，峰值 allocated 166.07 MiB、reserved 258.00 MiB。首次更新后的参数、梯度及优化器状态分别为 24.00、24.00、36.05 MiB。原始日志见 `outputs/p0-bf16.ZFK4Ll/train.log`，第 120 步 checkpoint 已发布，进程退出码为 0。配对的 FP16 长跑及峰值临时显存仍为 NOT RUN。

日期 2026-12-21。设备 RTX 4060 Ti 16 GB，WSL Ubuntu，PyTorch 2.9.1+cu128。使用 `scripts.base_train` 完整训练步，深度 4，序列长度 512，micro batch 1，total batch 512，15 次更新，前 5 步预热。数据为 `data/base`，tokenizer 为 `outputs/lccc_dsa_base_ab/tokenizer`。Attention 为 SDPA，CUDA Graph 已启用，预取关闭。未改变正式默认精度。

| 指标 | FP16 | BF16 |
| --- | ---: | ---: |
| 稳态 tokens/s，10 步 | 30,152 | 33,248 |
| 平均稳态 step time，按吞吐换算 | 16.98 ms | 15.40 ms |
| Peak allocated | 205.74 MiB | 179.74 MiB |
| Peak reserved | 296.00 MiB | 274.00 MiB |
| 参数存储，首次更新后 | 28.00 MiB | 24.00 MiB |
| 梯度存储，首次更新后 | 28.00 MiB | 24.00 MiB |
| 优化器状态存储，首次更新后 | 44.05 MiB | 36.05 MiB |
| 其他实时分配，首次更新后 | 25.68 MiB | 25.68 MiB |
| 峰值临时显存 | NOT RUN | NOT RUN |

FP16 与 BF16 的参数存储精度不同，因此此表不能用于单项优化的收益归因。临时显存峰值不能由峰值 allocated 减去首次更新后的静态存储直接求得，需要新增同步采样。15 步不足以判断长期稳定性、BPB 或生成质量。

P0 尚未通过阶段门禁。需补齐峰值临时显存、可靠的重复运行统计，以及 FP16 Checkpoint 恢复验证。BF16 恢复验证见下。P1 保持 NOT RUN。

BF16 checkpoint 恢复验证：另设 8 步训练计划，在第 4 步和第 8 步保存。将第 4 步模型、优化器和元数据复制到隔离目录，从第 4 步恢复至第 8 步，进程退出码为 0，且成功发布第 8 步 checkpoint。恢复后的第 8 步模型与原运行的 31 个模型状态张量逐项 `torch.equal`，全部相同。该验证覆盖 BF16 模型和优化器加载、继续更新及最终保存。未比较优化器最终状态张量。

补充实验：FP16 在独立目录 `outputs/p0_vram_fp16` 复测 15 步，稳态吞吐 23,519 tokens/s，峰值 allocated 182.07 MiB，reserved 278.00 MiB。与首次 FP16 吞吐差异明显，短测不足以作为 98% 门槛依据。首次恢复尝试遗漏 `--depth=4`，程序在寻找 d20 checkpoint 时退出。BF16 从第 15 步恢复并尝试将总步数改为 16，被冻结训练计划明确拒绝。两个失败都未验证恢复路径。下一轮须新建有中间 checkpoint 的训练计划，并从中间步继续至原定终点。

首次 FP16 运行使用了 `outputs/lccc_dsa_base_ab` 作为 base dir，因而在该目录发布了 d4 step 15 checkpoint。该目录原本含有既有输出，须核查是否覆盖同名 checkpoint。BF16 使用独立目录 `outputs/p0_vram_bf16`。

## BF16 投影损失分块配对复测

在 WSL 的单张 RTX 4060 Ti 上，真实 BASE 入口按 0、128、128、0 的顺序串行运行。四轮均使用 `data/base`、同一 tokenizer、深度 4、上下文 512、每步 512 Token 和 BF16。各运行 120 步并保存第 60、120 步，吞吐统计排除前 20 步。

| 损失分块大小 | 两轮稳态 Token/s | 中位数 | Peak allocated | Peak reserved |
| --- | --- | ---: | ---: | ---: |
| 0 | 61,268 / 59,179 | 60,223.5 | 166.07 MiB | 258.00 MiB |
| 128 | 62,702 / 58,627 | 60,664.5 | 158.00 MiB | 262.00 MiB |

分块的峰值 allocated 降低 8.07 MiB（4.86%），reserved 增加 4 MiB（1.55%）。吞吐中位数增加 0.73%，两组的轮间波动均大于该差值。按记录吞吐换算，稳态平均单步约为 8.50 ms 与 8.44 ms。四轮第 60 至 120 步之间的 31 个模型状态张量均变化，第 120 步模型与优化器张量均为有限值。两个同配置基线的最终模型最大绝对差为 0.21875。分块运行相对首个基线的最大绝对差为 0.2373046875 和 0.220703125。这些运行未隔离分块造成的参数差异。

原始日志与新 Checkpoint 位于 `outputs/audit-loss-chunk-ab.PcZJoQ/`。生产默认值保留。本轮未取得梯度逐项、短程 FP32 对照、分块恢复、验证 BPB 或生成质量验收证据。

首轮历史 FP16 恢复的第 60 步模型及优化器负载逐项相同。至第 120 步，模型有 30 个张量与连续训练不同，最大差为 embedding 的 0.0781406015，优化器的状态张量也有差异。两者第 120 步保存的 GradScaler、数据游标、训练调度、溢出计数、累计数据指标和 Torch RNG 状态相同。后续成功复测的模型与优化器张量逐项相同。历史差异根因仍未确认。

本轮最终状态为 **BLOCKED**。
