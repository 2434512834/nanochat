# 训练链路与断点续训验证

本次交付基线为 `main@ce3656f`，工作区还包含并行开发中的训练、评测和测试修改。只新增独立验证文件。按用户要求未运行任何测试、静态检查、预检、训练或 dry-run。所有结果均为 **NOT VERIFIED**，正式验收为 **BLOCKED**。

## WSL Linux 命令

在仓库对应的 WSL 虚拟环境中执行。下列命令是后续执行计划。各命令使用独立输出目录，未传 `--output` 时由统一入口分配。

```bash
cd /mnt/d/nanochat
python -m pytest -q tests/test_validation_training.py tests/test_validation_stability.py
python -m scripts.validation --module resume --profile cpu --seed 42 --timeout 900
python -m scripts.validation --module lifecycle --profile cpu --stages mid,cpt,sft --timeout 1800
python -m scripts.validation --module lifecycle --profile cpu --stages all --timeout 3600
```

GPU 轨迹请按实际硬件分别选择，显存上限沿用 [硬件配置](../configs/validation/profiles.json)。每次只启动一条单卡命令，子进程继承同一可见设备和分配器上限。

```bash
python -m scripts.validation --module resume --profile 4060ti --dtype bf16 --timeout 1200
python -m scripts.validation --module resume --profile 3090 --dtype fp16 --timeout 1200
python -m scripts.validation --module resume --profile a800 --dtype fp32 --timeout 1200
```

正式生命周期审阅只读取 `scripts.training_cycle` 的 v2 运行目录。下面的 `RUN_DIR` 须指向原始 `plan.json` 所在目录，并保留原计划绑定的数据、开发题库、教师和检查点路径。不会写入该目录或启动训练。

```bash
python -m scripts.validation --module lifecycle --formal --evidence "${RUN_DIR:?请设置原始训练周期目录}" --timeout 3600
```

## BASE 精确续训

[training.resume](../scripts/validation/training.py) 在本次尝试的新目录内用训练文本生成 Tokenizer 和隔离的训练、验证 Parquet。每次均由 [training_worker](../scripts/validation/training_worker.py) 在独立进程调用 `scripts.base_train`、正常数据加载器、GPT、MuonAdamW、RunRecorder 和 checkpoint_manager。子进程只包装观测点及 SIGTERM，保持原有损失、反向传播、优化器和保存流程。

- 两组都采用 4 步计划，1 层、128 维、2 头、长度 64，每微批 1 条，每步累积 2 个微批。固定 seed，启用严格确定性和 MHA dropout，使用 SDPA 和独立文档掩码。关闭 CUDA Graph 与 Dynamo 编译。初始和第 4 步执行 BPB 评测，避免把第 2 步信号退出时跳过评测误判为数据差异。
- 连续组运行 4 步。分段组在第 2 次成功更新的事件后向自身发送 SIGTERM，等待进程真正结束，检查最新可续训步骤、退出状态和检查点身份。第三个进程显式加载第 2 步并完成第 3、4 步。检查 run、attempt、恢复来源和各进程的实际步骤。
- 每一步逐位比较权重、优化器状态、更新前梯度、参数差值、学习率、训练调度、数据游标、输入、目标、文档标识、随机数状态、混合精度策略和 GradScaler。浮点数保留符号零差异，张量要求相同形状、类型和字节。比较有效监督数、全窗口损失和累积监督数。要求梯度与更新范数有限且非零，遇到 FP16 重试还要求两微批窗口逐位重放。
- 进程目录保留 `observed-N.pt`、`process-N.json`、原生事件和检查点。模块目录保留各进程日志、`steps.json` 及故障注入的 `faults.xml`。子进程最大显存写入 `metrics.child_peak_cuda_bytes`。观测会主动复制张量，耗时不可作为训练吞吐基准。
- 故障组在 CPU 临时目录复用 `test_checkpoint_faults`、`test_checkpoint_manager`、`test_lifecycle_budget` 和新增父模型拒绝测试。覆盖文件损坏、截断、缺失、SHA256 漂移、保存中断、重复发布保护、按需回滚到最近完整检查点、错误父模型和不兼容配置。显式错误请求必须拒绝，自动选择才可回退。不会破坏任一真实训练产物。

## 生命周期覆盖

`--stages` 接受下表的逗号分隔名称或 `all`。诊断模式固定 CPU FP32。单项选择运行对应的原生 pytest 节点和必要的独立诊断，完整选择额外调用 `scripts.lifecycle_smoke`，经 `stage_pipeline`、`training_cycle` 串联模型晋级、开发评测与生成。保留 `stage-tests.log`、`stage-tests.xml` 与原生周期目录。空集、跳过和运行失败均不能作为通过证据。

| 阶段 | 诊断入口与证据 | 仍需独立确认 |
|---|---|---|
| tokenizer | 编解码往返、同词表大小不同快照拒绝、周期训练 | 目标语料与发布恢复 |
| base | 真实 SIGTERM、保存、重载和续训 | 编译模式、多 Rank |
| indexer | 真实索引器训练、父模型及稀疏质量门槛 | 现有入口仅保存权重，优化器续训待接入 |
| mid | MID 实际更新、重复率门槛、完整周期七阶段 | 依赖并行工作区的 test_frontier_mid_sft |
| cpt | 中断重启、累积监督、内存和磁盘样本 | 正式窗口预算及扩展长度 |
| sft | 跨进程中断、续训、隔离及 DSA | 实际混合比例与大规模数据 |
| reasoning_sft | 编译独立训练和开发语料，使用 chat_sft 真实训练 2 步，重载权重检查变化及有效目标 | 封存测试集不参与训练或评分 |
| cold_start | 真实冷启动入口与晋级 | 正式教师数据 |
| distill | 教师检查点、蒸馏入口与恢复 | 大型教师及远程推理均未调用 |
| reward | 过程、结果奖励拟合与在线奖励头加载 | 正式奖励校准 |
| dpo | 真实偏好优化、两种损失路径和恢复 | 正式偏好数据 |
| rlvr | DAPO、受控轨迹、实际策略更新与停止恢复 | 自由采样成功率 |
| agent | 可控工具反馈轨迹，比较真实更新前后权重 | 自主生成工具策略能力 |
| continual | 跨阶段留存、重试、回滚和优化器恢复 | 长周期遗忘 |
| evaluation | 失败门槛阻止晋级、固定题库及结果复算 | 正式封存验收 |

旧测试保留各自固定的微型夹具、随机种子和容差。RLVR 与 Agent 的受控采样用于稳定地产生有区分度的奖励，策略参数通过真实反向传播更新。这些测试均不提供模型能力提升的证据。

## 正式只读审阅与限制

[training_evidence.audit_cycle](../scripts/validation/training_evidence.py) 读取并严格解析原计划、逐阶段 `decision-N.json`、`stage-N.json`、`eval-N-J.json` 和 `promoted.json`。即使只指定某个阶段，也会按完整父链读取，防止前置阶段缺失。按原计划还原 MID 的步骤、顺序、输入和验证门槛，重算固定题库评分、分母和领域退化阈值。对比已发布的模型与优化器分片、Tokenizer、父模型身份、可用的曝光计数、监督数据、奖励头和持续学习历史。

历史检查点无法证明每步梯度、初始 BASE 参数变化、实际优化器恢复、调度器加载及异常退出流程。只读模式即使所有可核查项一致，最高状态仍为 **PARTIAL**。缺失的阶段在 `missing_stages` 单独记录。未提供证据目录的正式模式返回 **BLOCKED**。额外自我改进分支、分布式运行中通信顺序及 CUDA Stream 生命周期不由该适配器证明。正式运行前仍需上游提供相应动态证据并执行真实多卡回归。

本轮未确认生产代码 Bug。历史梯度溢出、零监督更新、随机状态丢失、错误回滚、数据身份漂移、阶段切换、性能退化及其余仓库永久风险均未实测。未生成任何实测损失、性能对照或通过数量。
