# 分布式梯度与 SFT 周期检查点审计

GitHub main 基线为 a09a2cec570ded5a4f7e336fad1741a73b62a9cc。本轮从该提交新建 codex/distributed-audit。云端目录 /hy-tmp/nanochat-branch-review。服务器为 RTX 5060 Ti 16 GiB，PyTorch 2.9.1+cu128，Python 3.11.12。

## 复现与修复

| ID | 严重度 | 修复前 | 修复 |
| --- | --- | --- | --- |
| R01 | P0 | 双 Rank 在不同同形状参数上各有梯度 2、6，两种归约策略都静默写成 4。只有一个 Rank 进入梯度 collective 时，旧调用报连接重置 | 按参数序号一次汇总梯度存在性，在修改任何梯度前由所有 Rank 一致拒绝。两边都没有梯度仍保持 None。bucketed 不支持稀疏时也一起报错 |
| R02 | P1 | 两份有限的 BF16 约 2e38，原归约产生 Inf。FP16 两份 60000 的同类回归也失败 | FP16/BF16 在 FP32 计算缓冲区中先除再求和，最终才转回梯度 dtype，两种同步策略共用此逻辑 |
| SFT-CKPT-01 | P1 | 数据集驱动的 SFT 在 --eval-every -1、--save-every 1 下，第一个周期 checkpoint 由于 min_val_bpb=Infinity 在 JSON 发布前失败 | metadata 与 loop_state 都保存已支持的 null，恢复后等首次真实验证再设置最优 BPB |
| R06 | CI 证据缺口 | 基线 SHA 对应 push、schedule、workflow_dispatch、pull_request 查询均无运行记录，工作流本身缺少 main push 触发 | 新增 main 的 push 触发，只调整 CPU 门禁的执行时机。GPU 仍从既有手动入口触发，尚未在 GitHub 对本地新提交执行 |

实现位置为 [训练同步](../../nanochat/runtime/training_runtime.py)、[SFT checkpoint](../../scripts/sft/chat_sft.py) 和 [CI](../../.github/workflows/regression.yml)。分布式修复的契约是相同顺序的副本参数。FSDP2、优化器自己管理的通信路径、嵌套异构进程组属于另行验收的范围。原模型、训练目标、checkpoint 文件格式及已持久化的有限验证值含义保持一致。

## 云端真实数据

- Gloo 双 Rank 使用经过认证的 LCCC-base train Parquet 物理行号，按 12+12 分配 24 条样本。执行 6 次真实 GPT 前向、反向及 AdamW 更新，每 Rank 每步累积两次 microbatch，实际 684 个监督 token。两种策略相对单进程等价目标的最大绝对梯度差 1.32248e-7，参数更新后最大差 4.63799e-7。此次物理行号计划无重复和遗漏。
- 真实 LCCC val 精确分片探针覆盖 64 条唯一行，Gloo 聚合与单进程的计分行数、token、bytes 一致。现有的等长补齐流读取 80 次，仅 64 个唯一文档，额外重复 16 次。生产固定槽位评测仍按该采样语义，未通过 NCCL 精确扫描验收。
- Base 真正执行 CPU FP32、CUDA FP32、CUDA BF16 的连续 3 步与中断后 1+2 步。各精度内部的模型、优化器、游标及训练契约结果一致。末步验证 BPB 依次为 3.678781857、3.681541534、3.681531915。
- SFT 以同一个真实 Base checkpoint，分别用 accum 1/2/4/8 消费 32 条 LCCC 对话，观察 epoch 停止和终点 LR；另在 accum=4 下复现首个验证前的周期 checkpoint 故障。
- 单独用有限 loss 2.77258873、极端 hidden 压测 weight gradient 溢出。CPU 和 CUDA 的 hidden/bias 梯度是有限值、weight 梯度非有限。实际梯度门禁阻止了 AdamW 更新，参数和 optimizer 状态未变。此探针是更新门禁验证，磁盘上周期 checkpoint 原子性另由故障注入套件覆盖。

## 版本与剩余范围

主分支的 331 个跟踪源码、测试和构建配置按 LF 归一化计算 Git blob ID 后，与云端的路径及 ID 清单匹配。汇总 SHA256 为 5ac1974eabbb4de030924aa0732f94ee405228d64efba9506fac43cbf394d671。GitHub 基线和本地审计分支的结果分别记录。

R04 的 iter_parquet_paths_batched 整仓静态搜索只命中定义，Tokenizer 与 DataLoader 实际运行已有各自文件句柄复用逻辑。保留辅助函数，实际生产收益待测。R05 的动态可达性、全部入口和语义重复未完成。硬 token cap 已独立在本地 audit-next 的 d631353 回测，本轮从 main 开工，保留两个分支的可追溯性。RTX 3090、原生 FA2/FA3、多 GPU NCCL、生产多卡数据分配及多阶段小时级长训仍未验收。

证据日志包括 round8-before.log、round8-red.log、round8-target.log、round8-lccc-gloo.log、round8-docs.log、round8-sft-*.log、round8-head.log、round8-main-cpu.xml 和 round8-final-tests.xml，位于同级云端审计目录。

## 累计宽度和缩减精度对照

| SFT 梯度累计 | 更新次数 | 首次 LR 倍率 | 终点进度 | 最终 LR 倍率 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 32 | 0.80 | 100% | 0.00 |
| 2 | 16 | 0.93 | 100% | 0.00 |
| 4 | 8 | 1.00 | 100% | 0.00 |
| 8 | 4 | 1.00 | 100% | 0.00 |

dataset-driven 进度以累计窗口内已用样本决定。修复后 accum=4 的真实周期 checkpoint 在第 1 步写出 null，恢复后第 8 步权重、优化器状态和数据游标与连续运行逐位一致。无第 9 步 checkpoint。证据为 round8-sft-resume.log（修复前）和 round8-final-sft.log（修复后）。

真实 LCCC 梯度在 accum 1/2/4/8 下另做 BF16 通信探针。新归约与先将输入舍入至 BF16 再按 FP32 计算均值的结果逐位一致，正常幅度下和旧 BF16 路径逐位一致。相对全 FP32 输入结果，embedding 与 LM Head 的最大绝对差分别为 2.7334e-4、2.4508e-4，其中含输入和输出舍入。证据为 round8-bf16-real.log。双 Rank Gloo 的真实验证 BPB 与单进程分数差约 3.94e-7，计分为 64 行、1,926 token、7,160 bytes。

终版云端执行目录 audit-round8-final，5 个改动源码/测试/CI 文件的 LF 规范化 SHA256 与本地逐一匹配。终版测试日志为 round8-final-tests.log。

### 测试完成记录

- 当前修复终版全量云端回归 583 passed、2 skipped、102 subtests passed，耗时 273.70 秒。跳过项为原生 FA2/FA3。
- GitHub main 对应源码独立运行无 GPU 的离线 CPU 门禁，556 passed、8 skipped、18 deselected、102 subtests passed，耗时 216.21 秒。JSON 门禁携带 a09a2cec570ded5a4f7e336fad1741a73b62a9cc，日志和产物为 round8-main-cpu-v2.log、round8-main-cpu-v2.xml、round8-main-cpu-v2.json。该结果来自本次云端，GitHub Actions 是否实际触发待分支合入后核实。
- 新分布式定向用例在旧版 2 failed，在修复后 2 passed。首次 SFT 周期 checkpoint 的故障先在真实 GPU 回放复现，再加 CPU 入口集成测试。终版包括新增 3 个用例。

### 归约延迟 A/B

两轮按旧→新、新→旧顺序，在两套全量门禁退出后重放相同的 LCCC FP32 梯度。每组 5 次预热、30 次测量，计时边界为梯度同步调用，未包括训练前后向。

| 顺序 | 版本 | per_param p50 ms | bucketed p50 ms |
| --- | --- | ---: | ---: |
| A/B | 旧 | 14.37 | 7.11 |
| A/B | 新 | 20.73 | 8.05 |
| B/A | 新 | 18.80 | 7.53 |
| B/A | 旧 | 18.25 | 6.93 |

门禁增加一个小型 collective 与一次结果同步，修复后的每组中位耗时均高于对应旧版，组间有波动。以上是本机 Gloo 结果，不能外推 NCCL。相同实际梯度的数值误差上界在 A/B 中不变。原始资料为 round8-confirm-old-*.log 和 round8-confirm-new-*.log。
