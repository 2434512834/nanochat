# A100 与 A800 单卡正式训练

## D32 单卡 DSA 更新（基线 be9264d）

新建 A100、A800 单卡 DSA BASE 计划时，`runs/ampere.sh` 的正式入口和测速入口、[六小时窗口](formal_stages.md) 共用 SM80 的 `torch` 策略，注意力仍使用 SDPA。可用 `--full-sequence-backend=standard` 选择分块对照。旧课程读取冻结的 BASE 参数，旧窗口沿用原有身份校验。请为不同后端和微批分配独立目录，续训保持原配置。

- 默认 2048 上下文、每次更新 262144 个输入 token、微批 1、累积 128。两个正式入口都可用 `--base-microbatch=2` 选择累积 64，SFT 保持原值。微批 2 和 4 的容量与收益需要分卡、分显存规格实测。六小时窗口的 13000 词表和常规课程的 32768 词表不能直接比较吞吐。
- `torch` 允许整段计算。无 KV 缓存的普通 DSA 在长度不超过 4096 且批量 × 长度² × 索引头数不超过 2²⁶ 时满足整段条件。超限仍分块。日志中的 `dsa_full_at_max_len` 表示配置最大长度对应的分支，无法证明每次调用的 CUDA 内核。满足条件的 BF16 选择器仍可能使用 Triton，严格确定性模式会禁用该路径。
- `--benchmark` 或 `--verify` 下的 `--backbone=dsa --backend=sdpa --case=dsa-full` 固定其余开关，对比 standard 与 torch。不可同时指定 `--full-sequence-backend`。普通 `--autotune` 沿用显存余量和稳定性筛选。不同卡型、不同数据与不同词表分别记录结果。
- `ampere_numeric` 将策略传给各注意力层。`d32_preflight` 替换已有后端参数。整段训练走 PyTorch 稳定排序时，`_candidates` 在 gather 前压紧 Top-K 索引，减少反向持有的排序存储。没有改动排序规则、梯度公式和优化器。

**验收范围** 本次只做静态检查。P1 风险包括 BF16 离散选键分歧、参数更新漂移和显存不足。P2 风险包括冻结计划不兼容、测速与数值检查选择不同路径。新增用例覆盖参数对齐、旧计划、分块、并列分数、掩码、索引存储与梯度，均未执行。损失、梯度范数、更新量、优化器与 RNG 状态、精确续训、CUDA 生命周期、有效吞吐、峰值显存、耗时及利用率均待实测。采样、KV 读写、数据与分词、分布式通信接口保持原样，未做运行回归。本次没有训练放行结论。

## 变更前记录

基线 main 与 origin/main 为 bb75b86cd07c50851bf0ff6e00da77f560a9ed04。保留工作区已有的分领域门槛、数据增强撤回、评测、测试及未跟踪的实验产物。项目要求 Python 3.10+ 和 Torch 2.9.1。原单卡云实例 SSH 拒绝连接，新一轮运行环境尚未核验。

已确认正式入口硬编码 DSA、微批 1 和具体卡名。两卡已有相同的 SM80 配置。文本教师训练使用 response_ce，原来的 kd_active_only 仅支持 logits 教师。长文课程中单个正确答案可能只依赖最后一段。写作盲评未核对生成终止状态。增大微批、GQA 和稀疏投影能否改善端到端效率仍需实测。

1. runs/ampere.sh a100 或 a800 → scripts/launch_text.py → scripts/formal_plan.py → training_cycle → base_train、chat_sft、stage_train。新增显式共用计划、GQA 对照与微批选项，保留卡型预检、全局批次、数据和恢复约束。风险包括显存不足、跨卡非确定性、错误加载异构权重和阶段关联错误。
2. scripts/stage_train → nanochat/training_routes/stage_options.py、objectives.py → GPT 原生稀疏监督头。文本蒸馏与冷启动可选，保持掩码、损失分母、验证和配置绑定。检查空标签、预取路径、梯度、更新和恢复，避免捕获动态形状。
3. eval/context_curriculum.py → scripts/training_cycle.py 的长文保持检查。新增中文配对证据测试，防止仅靠末段猜中及训练暴露缺失。复用分领域回退门槛。scripts/reasoning_search.py → eval/promotion.py → scripts/self_improve.py，保护首答正确率。experiments/text_skills/writing/review.py 检查中断作答。检查题目隔离、终止状态、配对计分和错误晋级。
4. 在 tests/ 增加定向测试。云端对照固定模型、数据、预算和随机种子，分别验证两卡上的真实入口、BF16 与 FP32 数值、检查点与恢复、有效吞吐、显存、CPU 和 GPU 利用率。GQA 属于不同架构，另以等 token 和等算力比较质量。未验证的优化不改默认训练路径。

## 追加的精简基线计划

核对 bb75b86 中 GPT.init_weights 和 forward。standard 仅关闭 DepthMixer，native 默认仍执行 Smear、两个残差系数和 Backout。训练报告中的 rich plain、links、copy 分别为 178、155、161 题正确，改写分别为 46、1、8 题正确。links 在另一千题上多答对 15 题，单个实验不足以证明普遍退化。证据训练本来就只走单独的实验入口。

增加独立 plain 文本配置，沿用 text_profile 摘要和恢复校验。scripts/launch_text、formal_plan、base_train、model_scale → training_routes/architecture、rotary → GPT 构造、初始化、优化器、model_stats、前向 → checkpoint_manager → Engine 和 continuous_batch。风险包括旧配置注入缺失键、空优化器组、打包文档泄漏、分块推理和合批误读旧缓存。保留旧配置，拒绝冲突的实验模块。验证中性化 native 参考、整段及分块前向、参数更新、续训、旧配置回归和同预算小模型对照。实际新实例为 A100 40GB，原 Python 3.11.10，通过独立环境使用 Torch 2.9.1+cu128。

## 补充清理计划

首轮快照 ec593bb9 已通过云端短训。证据和复制实验仍需经 GPT.forward 和 Block.forward 传递私有参数。将监督逻辑收回 evidence_loss，只在实验前向期间给目标注意力层注册临时观察器。检查异常清理、并发隔离、投影次数、梯度、旧实验恢复，以及常规 BASE 训练复现。避免重复投影、常驻钩子和历史参数变更。

## 1. 修改摘要

直接调用 BASE 时默认仍为 GQA-2 和 ReLU²。A100、A800 的正式入口另行指定 DSA 和 SwiGLU。审查建议里提到的四项混合确实存在。native 初始化时残差系数从 1.15 到 1.05，初始嵌入系数从 0.20 到 0.05，Smear 系数为 0，Backout 系数为 0.2。把 residual_mode 设成 standard 只关闭深度混合器。

- 在 launch_text.build_plan 和 formal_plan.compile_recipe 增加显式 GQA 路线。保留原入口默认值，GQA 不运行 DSA 索引器。
- GPT 的 plain 配置不创建四项混合的参数、对应的优化器组和上一词嵌入缓存。保留原项目的嵌入归一化、Q/K 归一化及输出限幅。新旧模型使用不同配置摘要，禁止借旧检查点直接切换。
- 从 GPT 和 Block 的 forward 移除证据参数。evidence_loss 仅在实验调用期间观察目标层的 Q/K，正常返回和异常都会释放观察器。保留旧实验、复制数据、SwiGLU 和其他架构需要的门控。普通训练原先也不计算辅助损失，不能把历史实验中 30% 的吞吐差当成这次的加速。
- 保留现有目录和旧检查点的加载路径。未批量删除稀疏注意力、MoE、量化、视觉、控制头或推理实验。plain 正式计划关闭 FIM 和 MTP，排除额外残差、注意力输出门、N-gram 等。独立对照不会覆盖原训练目录。

## 2. 影响范围与使用

在仓库根目录生成计划。两个入口使用同一组参数，实际运行仍会检查当前显卡。共享计划不保证更换硬件后能逐位恢复。

```bash
bash runs/ampere.sh a100 --plan --shared-ampere-plan --backbone=gqa-4 \
  --base-microbatch=4 --sft-microbatch=2 --response-active-only \
  --protect-first-answer --max-domain-drop=0.02 \
  --qwen4-teacher outputs/qwen4-a800/qwen4_35b_a3b

bash runs/ampere.sh a800 --plan --shared-ampere-plan --backbone=plain --no-teacher
```

- gqa-4 表示四个 KV 头，保留 native 混合。plain 使用相同的 GQA 和 SwiGLU，去掉四项混合。正式 BASE 和 SFT 全局批次维持 262144 token。示例微批只用于检查参数传递，D32 的实际微批要根据上下文、显存和有效吞吐另测。
- 文本教师冷启动和蒸馏可通过 --response-active-only 仅投影监督位置，仍按实际目标计数归一化。空监督、logits 教师、分块 CE 或 CUDA 图冲突会报错。未开启时不向旧恢复配置添加新键。
- --max-domain-drop 按绝对准确率差限制常规阶段各领域从历史最佳分数的回退。0.02 即两个百分点。自定义阶段门槛沿用原指标。--protect-first-answer 同时保护每个领域的首次作答。写作盲评拒绝截断输出。
- --context-checks 接收 JSON 路径。示例为 `{"repeats":3,"budget":16,"min_binding":0.5,"min_retrieval":0.8,"min_understanding":0.7,"max_drop":0.02}`。配对题保持末尾相同，置换中段映射，两题都答对且正常结束才得分。可用 min_full_fraction 对 CPT 检查训练序列长度暴露。阈值需按独立验证集校准。

## 3. 历史 Bug 防复发检查

| 风险 | 本轮检查 | 边界 |
| --- | --- | --- |
| CUDA 与生命周期 | 预取、目标掩码、稀疏监督反向通过 | 未测 CUDA 图和长时间压力 |
| 数值稳定 | FP32 梯度对照、BF16 损失和更新通过 | 未覆盖所有低精度组合 |
| 各阶段训练 | BASE 与文本蒸馏短训、拒绝空监督通过 | 无完整多阶段训练 |
| 生成边界 | 截断、首答和双题判分回归通过 | 真实小模型未达能力门槛 |
| KV、注意力与服务 | SDPA、分块、合批和容量边界通过 | 外部 FA2 和 FA3 跳过 |
| 检查点与恢复 | BASE、蒸馏和证据实验中断恢复通过 | 未做跨卡精确恢复 |
| 数据与分词 | 教师包、任务划分和正式样例回归通过 | 未验证完整语料 |
| 分布式与优化器 | 单卡更新、优化器恢复和 Gloo 相关测试 | 未测多卡 NCCL |
| 性能与维护 | 固定预算对照、单次投影、观察器释放和并发隔离 | 短测不代表大模型吞吐 |

## 4. 新发现问题

| 编号与级别 | 根因及处理 | 检查 |
| --- | --- | --- |
| 1 · P1 | 旧 Ampere 脚本传入已废弃的 optimizer-audit-every。移除参数并对非零环境配置明确报错 | 解析器与 SH 参数对照 |
| 2 · P1 | 没有区分无混合配置时，旧参数补齐和缓存对上一词嵌入的假设会误用到新模型。按配置区分，拒绝混合缓存 | 新旧权重往返和连续合批 |
| 3 · P2 | 总分可能掩盖领域或首答退步，未完成的文字也可能进入评审。加入分领域、首答及结束状态检查 | 晋级、写作和推理测试 |
| 4 · P2 | 单题可凭末段猜测，缺少 CPT 长度记录时可能漏检。增加成对置换和记录校验 | 上下文课程测试 |

## 5. 测试结果

云端 Linux 单卡 A100-SXM4 40 GB，驱动 535.216.03，原 Python 3.11.10，项目虚拟环境 PyTorch 2.9.1+cu128，系统 Python 和系统 PyTorch 保持原样。关闭 torch.compile，离线模式，OMP/MKL 单线程。按用户要求仅在云端运行项目，未运行本地 WSL。以下三组按测试文件去重共 513 通过，0 失败，2 跳过。前两组在提取证据观察器之前执行，最后一组在最终代码执行，取代早期重复结果。

```bash
# 192 passed
python -m pytest -q -rsf tests/test_qwen4_teacher.py tests/test_launch_text.py tests/test_formal_plan.py tests/test_fixed_eval.py tests/test_quality_routes.py tests/test_reasoning_search.py tests/test_training_routes.py tests/test_text_skills.py experiments/text_skills/writing/test_review.py tests/test_stage_training.py tests/test_stage_prefetch.py data/tests/test_capability_tasks.py
# 154 passed
python -m pytest -q -rsf tests/test_cycle_gates.py tests/test_training_cycle.py tests/test_engine.py tests/test_reasoning_protocol.py tests/test_reasoning_loop.py tests/test_ar_candidates.py
# 167 passed, 2 skipped
python -m pytest -q -rsf tests/test_plain_profile.py tests/test_ampere_quality.py tests/test_continuous_batch.py tests/test_context_curriculum.py tests/test_evidence_training.py tests/test_ffn_registry.py tests/test_checkpoint_manager.py tests/test_kv_cache_gpt.py tests/test_gate_ablation.py tests/test_text_evidence.py
```

两个跳过项均为外部注意力后端 KV 测试。这个 A100 环境没有外部 FA2 包和可加载的 FA3 离线内核。历史 A800 实测见 [flash_validation.md](flash_validation.md)。本轮 BASE 显式选 SDPA。两卡 SH 语法检查和同参数共享计划比对通过。30 个修改或新增源码及测试文件的本地与云端 SHA256 清单摘要均为 `fe9190666a256be9df31233d6a58105f7525afd7e0378cfdd2e8362c8f656308`。

## 6. 数值正确性

- plain 与四项混合中性化后的 native 比较共同参数的 FP32 梯度，整段和分块 KV 输出也做对照，rtol 1e-5、atol 1e-6。种子 42 下，两个架构第 0 步所有共有权重逐位一致。
- BASE 精简版从第 8 步恢复到第 16 步。对每个检查点校验清单及独立发布 ID，再比较模型和优化器的 33、97 个叶项，逐项相同。数据加载状态、配置摘要、随机数状态和验证 BPB 一致。清理证据接口后，两套模型从零复跑 16 步，以上各项与清理前一致。
- 使用获准的 Qwen4 文本样例，不加载教师权重。两个学生从同一 plain 第 16 步开始，AdamW 蒸馏四步。验证 CE 从 5.653533 降至全投影 5.638557、仅监督投影 5.638612，最终权重最大绝对差 2.075e-6。后者从第 2 步恢复后与连续训练的模型和优化器 33、763 个叶项及 rank 状态相同，独立输出目录和对应恢复契约不同。第 2 至 4 步共 30 个张量更新，L2 为 0.011693。
- 两个学生的中文开发集严格和归一化得分都为 0/15。分领域比较没有净回退，但得分触底，无法据此判定保留了已有能力。512 token 探针的头、中、尾、段落和双题绑定均为 0，评测正确拒绝。没有放宽门槛或晋级模型。

## 7. 性能对照

在合成的重复中文短文上通过 scripts.base_train 测量。使用 4 层、宽 512、8 个查询头、4 个 KV 头、SwiGLU 隐层 1408、词表 265、独立文档、序列 512、每步 4096 输入 token、BF16 和 SDPA，约 1212 万参数。训练与验证数据分开，但模板很相似。验证只覆盖 16 篇、7750 字节。不同总步数采用各自的学习率计划，只在同一预算内比较。

### 微批实验

native，种子 42，32 步，均有 125020 个有效目标。稳态统计排除前四步。GPU 采样为 nvidia-smi 每 100 ms 查询一次，按训练事件时间截取。CPU 使用整个进程的用户加系统时间除以墙钟时间，100% 约为一个逻辑核。

| 指标 | 微批 1 | 微批 4 |
| --- | ---: | ---: |
| 稳态输入 token/s | 13623 | 53940 |
| 稳态有效 token/s | 12993 | 51448 |
| 峰值分配 MiB | 363.34 | 582.94 |
| GPU 平均利用率 | 15.7%（83 次） | 31.6%（21 次） |
| CPU 占用 | 103.1% | 105.4% |
| 总用时，秒 | 26.673 | 19.640 |
| 末步训练 CE | 0.44217 | 0.44996 |
| 最终验证 BPB，越低越好 | 0.692448 | 0.704345 |

有效吞吐约 3.96 倍，峰值显存增加 60.4%，总用时下降 26.4%。短窗口 GPU 采样只反映趋势。两组均更新 35 个张量，权重变化 L2 分别为 60.67 和 60.73。微批改变数值轨迹，保留显式选项。

### 架构实验

微批 4，种子 42、43、44。16 步时每组 62512 个有效目标，最终验证 BPB 中位数为 native 2.956483、plain 3.164957。早期短测可能和 CPU 回归重叠。下面的 64 步对照重新从零开始，交替两组的先后顺序。命令模板中的 DATA 指向合成分片，输出目录中已准备对应分词器。

```bash
python -m scripts.base_train \
  --device-type=cuda --gpu-model=auto \
  --compute-dtype=bfloat16 \
  --embedding-precision=C --attention=gqa-4 \
  --attention-backend=sdpa \
  --text-profile=$arch --model-type=dense \
  --ffn-activation=swiglu \
  --ffn-expansion=2.667 --window-pattern=L \
  --max-seq-len=512 \
  --depth=4 --aspect-ratio=128 \
  --head-dim=64 \
  --device-batch-size=$mb --total-batch-size=4096 \
  --dataset-path="$DATA" \
  --model-tag=$tag --num-iterations=64 \
  --timing-warmup-steps=4 \
  --eval-every=16 --eval-tokens=8192 \
  --core-metric-every=-1 \
  --sample-every=-1 --warmup-steps=2 \
  --save-every=64 \
  --packing-buffer-size=64 --independent-documents \
  --no-mtp \
  --fused-ce=off --cuda-graph=off \
  --compile-projection=off \
  --compile-rmsnorm=off --run=dummy --model-seed=$s
```

每种配置每次监督 250140 个目标。每对共有权重的起始值完全一致，逐步损失有限，更新量非零。

| 种子 | native 最终 BPB | plain 最终 BPB | native 有效 token/s | plain 有效 token/s |
| --- | ---: | ---: | ---: | ---: |
| 42 | 0.117843 | 0.854549 | 45249 | 50290 |
| 43 | 0.124116 | 0.869187 | 48452 | 51098 |
| 44 | 0.115329 | 0.887816 | 47185 | 50528 |

按中位数，plain 的有效吞吐提高 7.1%，峰值从 582.94 降到 572.20 MiB（−1.8%），进程用时从 24.528 降到 23.558 秒（−4.0%）。验证 BPB 每个种子都明显变差。native 更新 35 个张量，L2 为 72.24 至 74.94，plain 更新 30 个，L2 为 93.57 至 94.81。此处同时改变四项混合及相应优化器组，没有单独归因。BASE 日志未逐步采集梯度范数。

用 scripts.model_scale.estimate 对 D32、宽 2048、16 个查询头、词表 32768 的计划做参数估算。原生 MHA 为 1753219162，原生 GQA-4 为 1551892570，减少约 11.5%。plain GQA-4 为 1551892480，进一步只少 90 个参数。该估算没有测量 D32 的显存或训练质量。

### 文本蒸馏投影

单独测 2048 个位置中监督末尾 128 个、词表 32768 的 BF16 前向、反向和梯度裁剪。预热 5 次，交错 8 组，每组 40 次，CUDA Event 计时，不含优化器更新。完整投影与监督位置投影的中位耗时分别为 30.069、30.280 ms（+0.7%），分配峰值 798.91、476.99 MiB（−40.3%）。CE 分别为 10.3977365 和 10.3977375，梯度范数均为 2.0001144。该开关适合显存受限且监督稀疏的样本，不默认启用。

## 8. 最终结论

**PASS WITH LIMITATIONS** 适用于代码与单卡短训回归。保留正式架构默认值，以显式参数开放 GQA、plain 和微批对照。未证明四个组件各自的效果，未做等算力长期训练或 DSA 与 GQA 的同预算质量比较。未在本次 A800 真机、跨卡、多卡 NCCL、外部 FA2/FA3、12K 至 1M 真实上下文上复验。没有完整阶段语料，未完成正式训练或商业模型同题评测。能力验收未通过，实验权重不晋级。

云端验证包 `/hy-tmp/nanochat-check.98DGH8EX/ampere-report.tgz` 包含训练与测试日志、采样、指标核算脚本和源码摘要，不含权重或教师包。SHA256 为 `a6e547315883d6ddfab3734f3ad323fccb10f2552a2b0855e8710143b18bd47b`。自动审批因原始日志可能含敏感元数据、缺少对本次归档及本地目标的具体授权，拒绝 SCP 下载。归档仅保存在云端。
