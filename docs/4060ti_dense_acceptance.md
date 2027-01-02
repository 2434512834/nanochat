# RTX 4060 Ti 16GB Dense GPT 生命周期验收

## 基线和调用链

基准分支为 `chore/single-backend-cleanup`，HEAD 为
`8d34538a5038a7dbb0790edde1f07d4d5369ea20`。启动前工作树有既有未跟踪实验文件。
本地 `github/chore/single-backend-cleanup` 与 HEAD 一致，和 `origin/master` 的左右提交数为 66 / 1。
独立配置指定 dense、深度 2、宽高比 128、head dim 64、GQA-2、ReLU²、2048 上下文、
L 窗口、BF16、SDPA、单卡单进程、每设备批量 1。入口通过 `head_layout` 得到隐藏宽度
256、4 个查询头、2 个 KV 头，模型训练入口继续使用仓库的配置校验。

| 路线 | 实际入口和交接 |
|---|---|
| 数据与 Tokenizer | `data.cli convert` 发布隔离 Parquet，`scripts.tok_train` 读取训练分割并发布 Tokenizer |
| BASE | `scripts.base_train` 构造 GPT 和优化器，写入 `base_checkpoints` |
| CPT / MID | `scripts.mid_train` 定义 knowledge、math、code、logic、instructions、long、fusion，编译 CPT 阶段给 `scripts.stage_pipeline` |
| SFT | `scripts.chat_sft` 通过来源家族、标签和步数加载上游，输出 `chatsft_checkpoints` |
| 蒸馏、DPO、RLVR | `scripts.stage_pipeline` 传入上游目录、步数和身份，调用 `distill_train`、`chat_dpo`、`rlvr_train`，由 `stage_train` 保存和验证 |
| RL、Joint、Agent | `chat_rl` 是独立对话 RL 入口。阶段清单使用 `stage_pipeline` 的 RLVR 路线，Joint 和 Agent 有额外数据约束 |
| 调度 | `launch_text` 编译正式配方后交给 `training_cycle`。现有周期排序将 DPO 放在 RLVR 与 Joint 之后，本次通过独立清单调用阶段入口以保留请求顺序 |

`scripts.dense_campaign` 的内置 Campaign 流程覆盖 BASE 和 SFT。其预检调用了本分支已不存在的
`resolve_isolated_attention_backend`。新入口使用当前版本的 resolver 和真实训练 kernel
probe。现有 `configs/training/4060.yaml` 和 `configs/experiments/catalog.yaml#4060` 分别是旧 Campaign
配置及资源描述，本次不依赖其架构字段。

## 风险和验收方法

- 会话及样本泄漏通过隔离转换报告、三分割清单、行数、字段和分片 SHA256 检查。旧
  `data-local/parquet/lccc_base` 缺少当前会话隔离证明。
- BASE 对照以相同步数启动两次，第二次在中途发送 SIGTERM，再从已发布的 Checkpoint
  恢复。按已有 BASE 测试的逐位标准比较模型和优化器，并检查调度、RNG、数据游标和损失。
  严格确定性 SFT 及发生逐位差异后的 CPT 对照使用 SDPA 的数学路径和 eager 执行，
  保持 BF16、模型结构、数据和数值门槛一致。
- CUDA 异步、数值、训练监督、采样边界、Checkpoint、数据完整性、推理、分布式和性能
  九类风险以现有入口和回归测试覆盖。本次运行只涉及单进程，NCCL 和多 Rank 路径未验证。
- 每个阶段的完整验收需要有效的参数更新、评估和恢复证据。阶段没有对应的合格训练和验证
  数据时标记 BLOCKED。短程验收预算为 4 次更新，保存中间 Checkpoint 以便恢复对照。

## 运行

在 WSL 仓库根目录执行

```bash
python -m scripts.accept_4060ti_dense --root outputs/4060ti_dense_acceptance/full
```

`--smoke-lccc` 接受已隔离的本地子集目录，产物应使用独立运行目录。阶段清单中的
`args` 和 `gates` 使用现有 `stage_pipeline` 协议。证据保存在
`outputs/4060ti_dense_acceptance/`。
本地 OASST2 偏好对可用 `scripts/oasst_preferences.py` 从源 Parquet 重新导出。
首次生成时使用

```bash
.venv/bin/python scripts/oasst_preferences.py "data-local/oasst2/data" \
    outputs/4060ti_dense_acceptance/oasst2_preferences_2048
```

完整 LCCC 的转换输出在 WSL 原生 `/tmp/nanochat-4060ti-dense-lccc-8d34538`，
通过源文件和发布分片的 SHA256 绑定该数据版本。

## 实机证据

环境为 WSL 2 Ubuntu、Python 3.10.20、PyTorch 2.9.1+cu128、CUDA 12.8 运行时、
RTX 4060 Ti 16,380 MiB、SM 8.9。初次硬件检查占用 1,186 MiB。
模型实测 **18,219,038** 参数，FFN 隐层 1,024，embedding precision A。BASE 优化器实际
使用 AdamW 参数组和 Muon 矩阵组。运行均使用 SDPA 和 BF16。未启用 CUDA Graph 或 recompute。

用于小规模训练的本地隔离视图，清洗后有 8,152 条训练记录和 19,986 条验证记录。
Tokenizer 从该视图训练，词表 32,768，重载编码一致。分片和 Tokenizer SHA256 记录在
`smoke4/status.json`，完整数据来自 `data-local/raw/LCCC-base-split`。
完整发布读取 6,850,506 条原始记录，保留训练 6,692,291 条（69 个分片）、验证 19,986 条、
测试 9,971 条。会话隔离审计确认剩余精确跨分割重复为 0。
正式运行的分片与清单摘要为
`0f6750f15aeeccec6b49f610152915628b7e7b8fec8bde3e6feb8b1256007466`。
Tokenizer 训练采样 210,569 条文档、12,000,000 个字符，词表 32,768，重载验证通过。
其 SHA256 为 `f8608aed5345831174dc5e593715c0bfcfa2beb88a54dd577358de513b992a4a`。
正式 BASE 完成 4 步及独立 CUDA 推理，验证 BPB 3.979750 → 3.963357。
连续 4 步和 SIGTERM 后 2+2 步的 Checkpoint、优化器、学习率、RNG、数据游标、
梯度与权重摘要、损失轨迹均逐位一致，证据在 `full-cycle/status.json`。
正式 SFT 继承 Fusion 步 4，通过全量渲染后 token 序列防泄漏门禁后执行 4 次 CUDA 更新。
Assistant 监督 token 共 3,180，训练 CE 10.351342 → 10.234667，验证 BPB
3.9451 → 3.9108，独立测试 BPB 3.9012。连续分支显存峰值 allocated 1,041.03 MiB、
reserved 1,362 MiB。SFT 首次启动 535 秒，实测更新耗时合计 3.511 秒。
逐步回读确认四次更新分别改变 10,026,643、10,174,652、10,305,958、
10,409,486 个参数值，证据在 `full-cycle/sft_parameter_updates.json`。
正式 SFT 的 2+2 步对照通过，验证和测试报告连同采样游标、数据指纹、模型及优化器
状态一致。正式蒸馏继承该 SFT 权重，4 步使验证损失从 10.372221 降到 10.371541。
正式 DPO 继承蒸馏步 4，更新 4 次后验证损失为 0.689958，胜率 81.25%，平局率 0%。
正式 RLVR 从该 DPO 权重执行 CUDA rollout，验证正确率 0，首组无奖励差异，
训练入口拒绝了更新。最新可用模型为 DPO 步 4，独立推理成功，正式固定开发集
严格及归一化命中均为 0/15。
正式 MID 七站晋级和逐位恢复均验证通过。正式进程已写出两条轨迹，比较器漏导入
`torch` 造成的状态错误已修复。对已有 Checkpoint 的独立回读以
`full-cycle/native_readback.json` 为准，其中 Long 使用运行内已完成的严格对照产物。

| 阶段 | 实机结果 | 续训与状态 |
|---|---|---|
| GPU 和 Tokenizer | SDPA 前向、反向、KV 预填充和解码成功。Tokenizer 从零训练及重载成功 | PASS，范围为 LCCC 子集 |
| BASE | 4 步，训练损失约 10.3971 → 10.3676。普通执行 BPB 4.047140 → 4.031827，支持独立推理 | 严格重放 2+2 步 PASS，最终 BPB 4.0318959。普通执行的梯度摘要逐位门禁 FAIL |
| MID/CPT | 7 站各 4 步，全部通过原验证和回放晋级门禁。Long 站窗口限制为 2,048 | 7 站 2+2 步逐位对照 PASS。Knowledge 和 Long 在普通路径出现逐位差异，严格确定性复测通过 |
| SFT | 4 步，监督 token 3,395，目标损失 10.349506 → 10.252973。验证 BPB 3.9747，独立测试 BPB 3.9923 | 从 Fusion 接续的严格确定性运行 2+2 步 PASS，终验 BPB 3.969232，测试 BPB 3.987098。普通路径在步 1 的 AdamW exp_avg 有逐位差异 |
| 蒸馏 | 经 SHA256 验证的 Qwen 教师回答，训练/验证为 20/6 条。4 步验证损失 10.373282 → 10.372873 | 权重、优化器、RNG 及验证逐位对照 PASS。使用回答级蒸馏 |
| DPO | 本地 OASST2 人工排序，训练/验证 64/16 对。4 步，验证损失 0.693147 → 0.690130，胜率 81.25%，平局率 0% | 2+2 步逐位对照 PASS，参考模型参数 SHA256 相同且梯度关闭，独立推理已执行 |
| RLVR | 原始 SFT 权重完成 rollout，验证正确率 0；首个训练分组无奖励差异 | FAIL，入口拒绝零信号更新，有效步数为 0 |
| Agent / Joint | 缺少已确认合格的真实工具轨迹数据，且 RLVR 无晋级权重 | BLOCKED |

### MID 验证损失

| 站点 | 起始 | 结束 | 回放验证结束 |
|---|---:|---:|---:|
| Knowledge | 10.387639 | 10.385771 | 10.386023 |
| Math | 10.387193 | 10.381452 | 10.381943 |
| Code | 10.384567 | 10.378534 | 10.380990 |
| Logic | 10.386621 | 10.382104 | 10.378412 |
| Instructions | 10.383501 | 10.379597 | 10.376045 |
| Long | 10.383484 | 10.382406 | 10.374647 |
| Fusion | 10.375198 | 10.374416 | 10.374050 |

OASST2 转换保留同一首轮用户消息下的人工排序兄弟回复，使用源验证分割，排除跨分割
重复提示和树，保留原消息 ID 和排序，另记录源文件及导出 SHA256。首次 DPO 被 2,048
输入长度检查拦截。重试筛掉无法在该窗口完整编码的偏好对，保留原文和验证门槛。

BASE 首轮进程峰值 allocated 560.04 MiB、reserved 620 MiB。严格重放恢复峰值
allocated 1,336.21 MiB、reserved 1,732 MiB。SFT 普通执行峰值 allocated 718.29 MiB、
reserved 1,054 MiB。严格 SFT 恢复峰值 allocated 1,040.93 MiB、reserved 1,490 MiB。
Knowledge 严格恢复峰值 reserved 2,336 MiB。BASE 首次编译更新 36.56 秒，随后三个更新为 92、405、115 ms，
输入吞吐分别为 22,249、5,056、17,816 tok/s。SFT 后三个更新的监督吞吐为
3,122、4,648、3,584 tok/s，耗时 263、170、222 ms。样本不足以估计稳态吞吐。
板级 250 ms 采样单独记录在 `gpu-samples.csv`，它包含桌面与其他进程用量。
正式运行板级采样峰值为 **3,275 MiB**，最低可用显存为 **12,835 MiB**。
正式 BASE 和 SFT 日志中的最高 PyTorch allocated 峰值为 **1,336.30 MiB**。

独立推理输出例，SFT 步 4 对「你好」生成「只要 有明天少爷 入迷 今天 = 要 回来
我们 如果 应该 喜欢 那 做折中」。这是短程模型加载与生成检查。
DPO 步 4 也已独立加载推理。固定中文开发集的 15 项严格及归一化命中均为 0，
报告在 `smoke4/dpo_final_eval.json`。本次短程模型仍缺少可用于 RLVR 的任务能力。

## 回归与最终门禁

- 在 WSL 执行 `python -m scripts.accept_4060ti_dense --help` 和 Python 编译检查。
- 初次运行 `pytest -q tests/test_lccc_isolation.py tests/test_base_four_step_resume.py tests/test_lifecycle_budget.py tests/test_lifecycle_review.py`，
  46 通过、4 失败、10 跳过。4 例均在训练前被源码归档一致性检查拒绝，当时验收入口正在编辑。
  在代码稳定后重新运行这 4 例，4 例全部通过。
- 模型构造、Checkpoint、SFT Loss 累积及 completion Loss 用例补跑 145 例通过。
  Completion 的 9 个真实入口恢复用例单独执行，首轮 8 通过、1 在源码归档时检测到变更并中止。
  单独复跑该 DPO 用例通过。以上选定测试合计 204 例通过、10 例由测试条件跳过。
- 单进程 CUDA 生命周期、数值、训练及 Checkpoint 已有上述实测证据。多 Rank/NCCL、
  其他注意力后端、长于 2,048 的真实训练、跨 Tokenizer 的在线 logits 蒸馏和稳态吞吐
  未验收。
- 正式阶段的板级利用率、已用和剩余显存在 `full-cycle/*.gpu.csv`。现有 CPT 和
  蒸馏入口未逐步报告 CUDA Event 耗时及有效 token/s，本报告对这些指标留空。

**完整生命周期 BLOCKED。** RLVR 没有产生有效策略更新，Agent / Joint 没有已确认合格的
工具轨迹，完整 LCCC 的 WSL 原生转换与正式运行分别记录在 `full/convert.log` 和
`full-cycle/`。正式 BASE、七站 MID、SFT、蒸馏和 DPO 共 11 个训练阶段各完成 4 次
更新，逐位对照全部通过。原始状态日志、原生 Checkpoint 复查和显存采样汇总在
`full-cycle/acceptance.json`。正式末端阻塞项为 RLVR、Joint 和 Agent。

## 单卡补测

基线仍为 `8d34538`。本轮修改旧启动器的注意力预检、LCCC SFT 防泄漏检查及定向回归测试。
长上下文从正式 Instructions 步 4 单独分支，使用原有 CPT、Checkpoint 和 Engine 入口。
多卡和蒸馏未列入本轮。

- `scripts.dense_campaign` 移除了对已不存在的预检函数的调用，改用当前后端解析及 CUDA 实算预检。
  实测显式 `sdpa` 和默认 `auto` 均通过，后者在本机解析为 `fa3`。
- Long CPT 在 RTX 4060 Ti 上从 2,048 扩到 4,096，完成 1 次 BF16 SDPA 更新，实际监督
  4,096 个 token。验证损失 10.377351 → 10.376559，随后重载 Checkpoint 并执行 4,096
  token 前向。用 4,094 token 提示，整段和 512-token 分块预填充均生成同样的两个 token，
  推理峰值 allocated 148.69 MiB。Engine 拒绝 4,097 token 请求。
- SFT 缓存只用于启用分片验证的单进程 LCCC。首次仍逐条渲染并比较训练、验证和测试分割，
  成功后才写入缓存。复用检查绑定分片内容、Tokenizer、上下文、字符上限、代码和依赖版本。
  本地 8,152 条训练记录的隔离子集实测审计耗时 4.69 → 1.84 秒，两次各完成一次 CUDA 更新，
  训练 CE 均为 10.351200，测试 BPB 均为 3.9303。本轮未重新计时全量 LCCC。
- 旧普通 CUDA 回读在第一次更新就发现 BASE 和 SFT 的 embedding AdamW 状态分别有 2 个
  和 1 个元素差异，涉及 `exp_avg`、`exp_avg_sq` 和 master weight。该步保存的模型
  权重相同。CUDA 上重复的 eager/compiled BF16 embedding 和带掩码 SDPA 反向小探针未复现差异，
  因此尚未定位具体算子，也没有调整默认 CUDA 路径。
- WSL 定向回归 51 项通过，Shell 语法、Python 编译与 diff 检查通过。产物在
  `outputs/4060ti_followup/`。

待确认事项包括低层 `GPT.forward` 可以直接处理 4,097 token，它遵循 RoPE 物理容量，
直接调用者需要自行使用 `ContextPolicy` 检查请求上限。完整 LCCC 的转换产物原放在 WSL
`/tmp`，本轮启动时已经
不存在，原始训练资料及 Checkpoint 仍在。4,096 的长期训练质量及精确续训未覆盖。

### 正式 CLI 的 4,096 token 边界

用 `--inference-context-len=4096` 显式固定正式 CLI 的请求上限。此参数只能降低
Checkpoint 已有的运行上限。此次 CUDA 实测的文本有 4,090 token，渲染后有 4,094，
其中 BOS、用户起止和 Assistant 起始标记占 4 个位置。请求生成 2 个 token 时通过，
请求生成 3 个 token 时以总长超过 4,096 被拒。交互历史还会为可能补写的 Assistant
结束标记预留 1 个位置。

该 Checkpoint 的旧式 RoPE 表按模型上下文的十倍分配，可容纳 40,960 个位置。
直接调用 `GPT.forward` 能处理 4,097 token 的原因是它检查这张物理表的容量。
正式 CLI 和 Engine 使用同一个 `ContextPolicy` 检查渲染后的提示长度与生成预算。
实测日志位于 `outputs/4060ti_followup/cli-context-boundary.log`。

后续按统一预算修改了普通 native CLI。单次和交互请求都为 Assistant 结束标记预留
1 个位置，算术重试使用同一规则。4,094 token 提示只剩 1 个生成位置。
本轮也增加了 `--sdpa-kernel`，必须与显式 `--attention-backend=sdpa` 一起使用。
4060 Ti 验收的 BASE 和末端 CLI 推理固定为 `math`，其它可选值为
`flash`、`efficient` 和 `cudnn`。选定的内核不支持当前输入时应报错。
更新后的 GPU 验证记录在 `outputs/4060ti_followup/cli-context-fixed-math.log`。
