# 文字模型清单第七轮开发

## 修改前记录

已读[防复发规范](../regression-audit-policy.md)、有关的数据、训练和历史审计以及[逐行清单与前六轮记录](llm_recheck_development.md)。本轮基线 main@969605f505095606950f5ed4fa35be52d92606be，与本地 github/main 差异 0/0。Git 默认折叠目录计 172 个已修改文件、216 个未跟踪条目，无暂存。保留现有开发、实验、检查点和其他并行工作。环境沿用此前的只读记录，WSL2 Linux 6.18.58.1，Ubuntu 24.04.1，Python 3.12，PyTorch 2.9.1+cu128，CUDA 12.8.90，Triton 3.5.1，pytest 8.4.2，RTX 4060 Ti，驱动 621.47。按用户要求先开发，暂不执行任何验证。

### 目标、现状、调用链、风险和验收计划

1. 第 18、21、41、150、197 行。stage_train.load_examples → DiskExamples.extend 与 prepare_datasets 在连续写入时反复定位，防泄漏和长度排序会先后解析同一批记录。拟顺序追加，在已有扫描中提取保留样本的长度，再稳定重排索引。风险为读写交替覆盖、跨源去重顺序、等长项顺序及样本身份。计划对照磁盘与内存、恢复抽样、读写次数和真实阶段入口。
2. 第 90、106、107、137 行。stage_train → rollout_model → snapshot → policy_update 对专家并行策略在每个 rank 构造完整推理副本，采样结束后仍跨越反向阶段存活，队列投递也会先建模。拟缩短本地副本寿命，在远程队列按组还原专家到 CPU。风险为采样线程仍在使用策略、跨 rank 聚合顺序、主机占用、状态命名和快照版本。计划覆盖重试、回收、远程回包、专家权重还原和真实 Gloo/NCCL。
3. 第 8 行。BASE → GPT.forward → auxiliary_loss → PredictionLayer 在每一预测深度重复构造分段和整张注意力掩码。拟复用分段，并为专用解码器增加默认关闭的分块注意力和重算。风险为重复文档 ID、跨段预测、旋转位置、舍入、图捕获和恢复。计划对照掩码、损失、梯度、更新、长序列峰值和中断重放。
4. 第 15、32、41、83、167 行。stage_train.sample → FairSampler.index 每次抽取都按相同的来源与轮次重建随机排列参数，取阶段权重也会重复搜索。拟按来源缓存当前排列并减少阶段查找。风险为切换阶段、种子或大小变化、采样信用、预取游标和多 rank 重叠。待用原抽样公式、随机状态、跨轮和恢复轨迹作对照。
5. 第 32、41、124、167 行。CPT 的 CorpusWindows → Exposure → publish → supervision_report 反复在 checkpoint 回放整个已提交前缀计算文档覆盖。拟按来源增量维护覆盖，保留报告字段、最终门槛和旧存档格式。风险为多窗文档、未提交预取、跨 rank 计数、跳步、倒退和索引失效。计划对照完整重放、换源、恢复、阶段边界和内存。
6. 第 5、25、51、111、141 行。可选持续学习的 Continual.mix/evaluate → prediction 对整个上下文投影，验证还会逐条同步。拟让原生 GPT 在显式配置下按有效行分块进行回放学习及保留能力评测。风险为温度、软硬权重、尾块、掩码、模型兼容、失败回滚与验证门槛漂移。计划对照 CE、KL、精确回答、无监督拒绝、参数更新和续训。

后续统一在 WSL 同设备、种子、权重、语料和精度下进行定向与回归测试及真实入口对照，按九类风险核对梯度、范数、更新、优化器状态、RNG、故障传播和断点。同步预热后比较吞吐、耗时、CPU 与 GPU 利用率、峰值主机内存和显存及变化比例。

开发中补充。持续学习和同词表蒸馏需要相同的分块反向重算、短尾加权和行对齐约束。拟把 distillation.py 末尾的分块循环提取到 chunked_loss.py，复用已有重算函数，保留各自 CE、教师概率和 KL 公式。旧同词表多教师及路由蒸馏也须纳入回归。持续学习评测按有限数量分组回读，保留原 Python 顺序累加和每条回复全部命中的口径。

第 5 项补充。CPT 的 example_weight 已按最终移位标签统计有效目标，成功更新后 Exposure.record 又逐个标签重新统计。拟让成功更新使用本次训练的原始整数权重，避免再扫一次长序列。在 FIM、重叠窗口和多来源场景对照独立统计，确保仍按已提交的样本顺序记账。

## 开发交付记录

### 1. 修改摘要

| 原表行号 | 调整 | 生效条件 |
|---|---|---|
| 18、21、41、150、197 | 磁盘样本连续写入，数据保护扫描同时提取长度，按保留项的索引稳定排序 | `--example-storage disk`，合并扫描还需 `--sampler length` 和 reject 或 dedup |
| 90、106、107、137 | 专家并行 RLVR 的本地推理副本在采样后释放。队列投递按组还原专家权重至 CPU | 既有专家并行 RLVR 路径 |
| 8 | 多词元预测复用分段，隔离文档切换，专用解码器支持分块注意力 | BASE 新训练用 `--mtp-attention --mtp-depth N --mtp-block-attention`，N 为正数 |
| 15、32、41、83、167 | 公平抽样按来源复用当前轮次的起点和步长，按起始步二分查找配方 | `--sampler fair` 或既有阶段采样计划 |
| 32、41、124、141、167 | CPT 文档覆盖率按已提交窗口增量统计，复用训练目标计数 | 原有覆盖门槛 `--min-train-coverage`，监督量复用适用于 CPT |
| 5、25、51、111、141 | 持续学习按监督位置分块回放，保留能力评测分组读取结果 | `--continual-config` 所指 JSON 中增加顶层字段 `"replay_chunk_size": 128`，128 仅为示例 |

### 2. 影响范围、上游依据与取舍

**磁盘样本。** 第 18 行补读 [Transformers 的 LengthGroupedSampler](https://github.com/huggingface/transformers/blob/main/src/transformers/trainer_pt_utils.py#L542-L582)，短码 `eb9dc703e4`。上游可接收预先计算的长度。[Axolotl](https://github.com/axolotl-ai-cloud/axolotl/blob/main/src/axolotl/utils/data/sft.py#L51)也区分加载路径。本地保留原长度课程与随机访问语义。[DiskExamples.extend](../../nanochat/training_routes/disk_examples.py)在写入前判断位置，读操作改变指针后才重新定位到末尾。完整写入后才登记偏移。[prepare_datasets](../../nanochat/training_routes/sampling.py)利用已有去重或防泄漏扫描收集幸存样本的长度，省去为排序再解析全部 JSON。长度数组暂占每条 8 字节，排序仍需索引内存。跨来源第一条保留规则、并列顺序和 StageExample 身份保持原定义。

**专家并行采样。** 第 107 行补读 [slime 的采样后卸载](https://github.com/THUDM/slime/blob/main/train.py#L49-L67)，短码 `ffbb5d7430`。第 137 行 [ART](https://github.com/OpenPipe/ART/blob/main/src/art/megatron/train.py#L1051)提示关注生成版本与会话身份。[policy_update](../../nanochat/training_routes/policy.py)在本地采样前才还原专家，所有动态重试及预取线程结束后释放推理副本，然后进行旧策略计分和更新。[队列快照](../../nanochat/rollout/service.py)调用[还原函数](../../nanochat/training_routes/parallel.py)，各 rank 仍按全局专家编号组装独立版本。远程发布省去训练卡上的整套推理模型，但每个发布进程会在 CPU 暂存完整专家权重，快照文件写入量没有减少。独立评估仍使用本地推理模型。

**多词元预测。** 第 8 行补读 Megatron-LM 的[掩码和标签移位](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/multi_token_prediction.py#L1386-L1399)和[深度循环](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/multi_token_prediction.py#L2718)，短码 `79beb4f0a5`。[辅助预测层](../../nanochat/training_routes/mtp.py)保留首个有效位置掩码和教师输入切片，连续文档段只计算一次。文档 ID 形如 A、B、A 时，两个 A 属于不同的段。共享 FFN 和专用解码器的未来标签都不能越过中间边界。这条边界修正也作用于未开分块的旧路径，包含此类输入的历史损失和续训轨迹可能变化。

专用头可复用原生的分段 SDPA，按 512 个查询分块，反向重建块掩码，保留块前可见的历史键值。分块打开后矩阵形状与舍入可能改变。[BASE 入口](../../scripts/base_train.py)绑定恢复设置，旧断点未记录时默认关闭。不改推测解码和验证目标。

**公平采样与覆盖。** [SmolLM 多源配置](https://github.com/huggingface/smollm/blob/main/text/pretraining/smollm1/config_smollm1_360M.yaml#L10)、[Nanotron 的阶段已消费量](https://github.com/huggingface/nanotron/blob/main/run_train.py#L61)和 [torchtune 的数据迭代恢复](https://github.com/meta-pytorch/torchtune/blob/main/recipes/full_finetune_single_device.py#L514-L522)用于区分权重、已消费样本和预取位置。[FairSampler](../../nanochat/training_routes/fairness.py)按来源只留一组排列参数，种子、数据大小或轮次改变时重算，恢复时清空。配方仍按原始来源顺序计算权重与信用。[阶段入口](../../scripts/stage_train.py)用已校验的递增起始步查找阶段，动态调权保留逐次计算。

[Exposure](../../nanochat/training_routes/exposure.py)仅使用跨 rank 汇总的已提交计数。在一个文档含多个窗口且首轮未结束时，每个来源使用每文档 1 位的标记，后续发布只扫描新提交的全局窗口。单窗文档和完整轮次直接计数。回退、来源索引替换或排列改变时重新构建，续训首份报告按原计数重放。缓存不进入检查点。计数按文档第一次被抽到时登记，不把预取和重复窗口当成新文档。CPT 成功更新后复用本次目标分母所用的未归一化整数计数。

**持续学习。** [BERT 选行](https://github.com/google-research/bert/blob/master/run_pretraining.py#L240)、[RWKV 输出层分块](https://github.com/BlinkDL/RWKV-LM/blob/main/RWKV-v7/train_temp/src/model.py#L863)、[MiniLLM 的回复区间](https://github.com/microsoft/LMOps/blob/main/minillm/minillm/losses.py#L126)和 [Mistral 的有效标签分母](https://github.com/mistralai/mistral-finetune/blob/main/finetune/loss.py#L7)为参考。[Continual](../../nanochat/training_routes/continual.py)默认分块值为 0。正整数启用时，保留完整输入主干，使用原主机标签选行，冻结教师和学生的输出头按块投影，反向重算投影与损失。沿用回放原有的教师 softmax、学生 log_softmax、温度平方与混合权重。与[同词表蒸馏](../../nanochat/training_routes/distillation.py)共用[按行数加权的重算循环](../../nanochat/training_routes/chunked_loss.py)，不平均各块的均值。

保留能力评测每组最多合并 64 条样本的损失和命中结果，按原顺序在主机累加。一次回答全部监督位置都正确才算命中。回放损失非有限时先报错，避免提前缩放既有主任务梯度。配置随既有 continual 合同保存，原断点精确恢复需保留原 JSON 字段。临界指标可能受分块舍入影响，需在原保留能力门槛下比较回滚次数。

### 3. 历史 Bug 防复发检查

| 风险类别 | 关联点及待测内容 | 结果 |
|---|---|---|
| CUDA 生命周期 | 预取线程释放、EP 聚合、主机拷贝、块重算及图捕获 | 未验证 |
| 数值 | BF16、软硬混合、短尾权重、非有限回放和接近门槛的保留评测 | 未验证 |
| 训练阶段 | MTP 标签、监督分母、成功更新、失败重试、跨阶段回放 | 未验证 |
| 采样和上下文 | 来源信用、不同 rank 的步长、采样种子、动态重试、输入全长 | 未验证 |
| KV 与注意力 | 分段 SDPA、出现重复 ID 的非连续文档、原推理和采样对照 | 未验证 |
| 检查点 | 旧 MTP 配置、已提交计数、覆盖重建、回放合同和权重快照 | 未验证 |
| 数据与分词器 | 磁盘偏移、跨来源去重、身份、并列长度、分词后监督位置 | 未验证 |
| 分布式与优化器 | 专家全局编号、Gloo/NCCL 通信顺序、梯度、动量与回滚 | 未验证 |
| 性能与代码质量 | 读写次数、主机暂存、首次恢复开销、峰值显存、长短序列对照 | 未验证 |

### 4. 新发现问题

- P0 潜在影响为错误还原专家、跨文档监督、已提交进度与恢复错位。尚无运行证据排除相关回归。
- P1 包括旧分段按 ID 相等重连、推理副本跨反向存活、回放门槛受舍入影响。已调整分段和生命周期，并保留可关闭的分块路径。
- P2 包括额外索引和主机权重开销、短输入的重算成本。P3 为旧训练路由表未列出公平采样、专用 MTP 解码器和持续学习分块配置，已更新[参数表](../训练方法/training_routes.md)。

### 5. 测试结果

新增或扩展的用例包括[磁盘样本](../../tests/test_disk_example_io.py)、[专家快照](../../tests/test_rollout_snapshot_memory.py)、[MTP](../../tests/test_mtp_block_attention.py)、[公平采样](../../tests/test_training_fairness.py)、[CPT 覆盖与监督量](../../tests/test_lifecycle_budget.py)和[持续学习](../../tests/test_continual.py)。后续还需回归[同词表蒸馏](../../tests/test_kd_chunking.py)及各真实训练入口。

按用户要求，验证命令无，执行 0，通过 0，失败 0，跳过数未统计。仅阅读开发所需的项目资料、基线和源码。未运行检查工具、编译、单测、训练、分布式或性能验收。计划使用开头记录的 WSL 环境。

### 6. 数值正确性

损失、梯度、梯度范数、参数更新、优化器状态、随机状态、恢复及回滚均未验证。

### 7. 性能对照

新旧吞吐、峰值显存、主机内存、耗时、CPU 与 GPU 利用率和变化百分比均未测量。未对训练速度、显存节省和模型质量作实测结论。

### 8. 最终结论

**BLOCKED**。本轮六处开发及回归用例已写入工作区，按用户要求暂缓验收。

第 5 项补充。CPT 的 example_weight 已按最终移位标签统计有效目标，成功更新后 Exposure.record 又逐个标签重新统计。拟让成功更新使用本次训练的原始整数权重，避免再扫一次长序列。在 FIM、重叠窗口和多来源场景对照独立统计，确保仍按已提交的样本顺序记账。

开发中补充。持续学习和同词表蒸馏需要相同的分块反向重算、短尾加权和行对齐约束。拟把 distillation.py 末尾的分块循环提取到 chunked_loss.py，复用已有重算函数，保留各自 CE、教师概率和 KL 公式。旧同词表多教师及路由蒸馏也须纳入回归。持续学习评测按有限数量分组回读，保留原 Python 顺序累加和每条回复全部命中的口径。
