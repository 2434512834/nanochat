# 文字模型清单第三轮开发

## 修改前记录

沿用[逐行资料](llm_recheck_development.md)与[第二轮记录](llm_recheck_round2.md)，已读[防复发规范](../regression-audit-policy.md)及历史审计资料。按用户要求仅开发，不运行项目、测试、编译或基准。下列均为静态发现与待验方案。

基线为 `main@969605f505095606950f5ed4fa35be52d92606be`，相对本地 `github/main` 提交差异 0/0。开始时 Git 默认目录折叠统计 135 个已修改、146 个未跟踪条目，工作区仍有并行在途改动，包括 SFT、数据审计与近似重叠。保留已有改动、实验和权重。只读查看 WSL2 内核 6.18.58.1、Python 3.12 环境安装元数据、Torch 2.9.1+cu128、CUDA 12.8.90、Triton 3.5.1、pytest 8.4.2、RTX 4060 Ti 和驱动 621.47。

### 路径、风险与后续验收计划

1. 第 116 行 [H2O](https://github.com/h2oai/h2o-llmstudio/blob/main/llm_studio/src/models/text_causal_language_modeling_model.py#L68)。`scripts/training_cli.py` → `chat_sft.py` 验证和终测 → `chat_sft_core.py` 打包 → `evaluate_sft_metrics`。尾批可能包含整行和共同尾列的填充。拟在转成设备张量前统一裁掉纯填充，保持训练固定形状。风险是标签错位、区域和任务分母、分布式空分片、早停和恢复契约。待对照满批、短批、文档隔离、EOS、分块评测和恢复。
2. 第 65、149 行 [重排](https://github.com/QwenLM/Qwen3-Embedding/blob/main/README.md#L238-L259)与[隐藏行选择](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen2/modeling_qwen2.py#L458)。`scripts/rank_replies.py` → Engine.rank_replies → `nanochat/reasoning/phrases.py` → 条件概率。已有提示复用仍会重复计算多个回答公共前缀。拟可选复用相同的预测分布，保留多词答案、EOS 和长度。待对照分叉、前缀关系、完全相同、候选分块、非法分数、上下文上限、缓存独立和近似平局。
3. 第 38、81、94 行 [RedPajama](https://github.com/togethercomputer/RedPajama-Data/blob/main/app/src/dedupe/minhash.py#L8)、[Marin](https://github.com/marin-community/marin/blob/main/lib/marin/src/marin/processing/classification/deduplication/fuzzy_minhash.py#L39-L57)和[Open-Instruct](https://github.com/allenai/open-instruct/blob/main/open_instruct/decontamination/search.py#L68-L110) 提供数据检查线索。固定评测和盲测 → `eval/near_overlap.py`，语料发布 → `nanochat/corpus/release.py`。拟减少无关字符片段存储及同一集合重复构造，保留归一化、全文包含和精确分数。待对照跨块、重复、重排、临界浮点阈值、长尾命中、来源定位与跨集合发布。
4. 第 111 行 [回复评分](https://github.com/microsoft/LMOps/blob/main/minillm/minillm/losses.py#L126) 后续本地优化。`scripts/stage_train.py` → `training_routes/sampling.py` 的 hard 采样 → objective → 权重归约 → backward。原来每候选调用一次 item，某个非首位 NaN 可被 Python max 隐藏。计划和 `conditional_kd.py` 共用有界标量回读并在现有权重归约同步异常。待验首项并列、末候选、非有限、超大候选数、RNG、归约顺序、无额外优化器更新。
5. 第 125 行 [Instella](https://github.com/AMD-AGI/Instella/blob/main/scripts/train.py#L212)。阶段训练当前在真正保存时才走完整写入路径。拟加默认关闭的首轮更新前 I/O 预检。`stage_options.py` → `stage_train.py` 现有存档组装 → 临时目录 → `checkpoint_manager.py` 实际写入与读取 → 逐 rank 检查分片 → 同步清理。兼顾 `training_ops/runtime.py` 计时窗口。风险是伪造正式存档、主机内存、首步无动量、分片不可读、错误后集合通信错序、污染 RNG 或恢复配置。计划后续 WSL 测临时目录隔离、原有存档不变、读写故障、分片丢失、单卡和多 rank、原地续训和首步参数。此次仅开发入口，不调用预检。

所有性能结论须后续在相同输入、模型、种子、设备及精度下预热并同步做 A/B，记录任务指标、梯度和更新、吞吐、峰值主机和设备内存、实际同步次数与端到端耗时。

## 开发交付记录

### 1. 修改摘要

| 表格行 | 功能与入口 | 启用方式 |
|---|---|---|
| 116 | [SFT 留出集评测](../../scripts/chat_sft.py)去掉整批共同的尾部填充列和连续空尾行 | `scripts.chat_sft --sft-eval-trim-padding`，新任务默认关闭 |
| 65、149 | [候选回答评分](../../nanochat/reasoning/phrases.py)共享提示、公共回答段和分歧位置的下一词分布 | `scripts.rank_replies --share-answer-prefix` 或 `share_answer_prefix=True`，默认关闭 |
| 38、81、94 | [长文重叠扫描](../../eval/near_overlap.py)提前排除分数上界过低的匹配，[语料发布](../../nanochat/corpus/release.py)复用片段集合 | 沿用原入口和阈值，自动生效 |
| 111 | [难例选择](../../nanochat/training_routes/sampling.py)将候选损失按最多 64 个标量一起回读 | 已启用 `--sampler hard` 的阶段自动使用，在线蒸馏共用比较函数 |
| 125 | [检查点读写预检](../../nanochat/training_routes/checkpoint_probe.py)隔离试写并逐进程读回 | `scripts.cpt_train`、`scripts.distill_train`、`scripts.chat_dpo`、`scripts.rlvr_train` 的 `--checkpoint-preflight`，默认关闭 |

### 2. 影响范围和选择依据

- **SFT**。从打包时的文档编号确定真实边界，保留末个真实词元用于右移标签，同步处理掩码和区域。只影响验证和终测。可和首轮 `--sft-eval-chunk-size` 组合。评测改走未编译模型，支持稠密注意力及稠密前馈，拒绝 DSA、QSA、混合变体和专家路径。选项进入恢复契约和评测记录，续训省略时继承原设置。短留出集和尾批更值得对照，满批可能多付出裁剪判断和即时执行的开销。
- **回答排名**。按同一请求、相同提示的候选计算公共前缀，最多共享到最短回答的倒数第二个词元。最后一个目标保留为预测目标。首个分支词元共用全词表归一化，剩余词元分组独立前向。完整答案、调用方指定的结束标记、原始长度和顺序均参与各自评分。原 `--reuse-prefix` 只复用提示，保持可用。近似平局可能受低精度舍入影响。短答与长提示组合需衡量缓存复制成本。
- **长文扫描**。按 4096 个片段起始位置分块，块尾读足片段宽度。设题库最大不同片段数为 M，文档当前不同片段数为 D，Jaccard 交集至多为 M，并集至少为 D。只有 M/D 严格小于阈值才排除常规相似度命中。需要检查连续包含时，继续扫描并保留题库相关片段，最终回原文核对顺序与连续性。未截断文本、引入 MinHash 或语义判定。原始行、规范化全文和题库索引仍占内存。发布路径继续把已丢弃重复样本加入索引，防止跨集合重复链遗漏。
- **难例选择**。保留原抽样顺序、前向次数、同分首选及有效目标分母。非有限候选即使落选也报错。单进程直接抛错，多进程将错误数与本轮样本权重一起求和，失败时在反向前中止。沿用原有专家并行限制。在线蒸馏单候选仍跳过预评分。此为本地采样器改动，不涉及新增训练目标。
- **检查点**。在输出目录持锁、首次更新前，或恢复后继续更新前，临时建立 `.stage-io-*` 子目录。复用正式状态组装、写入、完整性检查及加载入口，标为 `diagnostic` 排除自动选取。用 CPU 内存映射读回，主进程对照完整权重，各进程对照分词器、恢复契约、本地优化器分片与 RNG 等状态。汇总错误后清理临时目录。无需向当前模型和优化器装载测试数据。选项只要求当前各进程一致，不改变续训设置。正常保存仍使用原路径。新训练首步前 Adam 可能尚无动量，后续存档通常更大，成功试写也不能证明将来容量充足或训练可精确续跑。额外 I/O、文件校验、主机内存和运行计时均有成本。强制杀进程可能遗留诊断目录。

第 112 行的 [MiniPLM 差分排序](https://github.com/thu-coai/MiniPLM/blob/main/scripts/miniplm/difference_sampling/compute_difference_scores.py#L28) 仍缺少绑定相同文档、分词和分母的双模型得分。现有偏好核验器产生的是回答质量信号，本轮未直接套用差分筛选。

### 3. 九类历史风险

| 类别 | 处置和后续重点 | 状态 |
|---|---|---|
| CUDA 生命周期 | 在转换设备张量前裁剪，候选分块仅保留标量。待对照预取、流等待、分支缓存与回读同步。 | 未验证 |
| 数值稳定性 | 排名保留全词表分母，拒绝非有限候选，重叠上界用严格比较。需检查临界值与低精度平局。 | 未验证 |
| 阶段训练 | 原训练打包形状不变。待比较评测分母、早停、难例选择、梯度和更新。 | 未验证 |
| 采样与上下文 | 保留原抽样次序和末词边界。待测完全相同、相互包含、满上下文和多轮。 | 未验证 |
| KV 与注意力 | 只在请求内共享基准缓存，各批单独派生。待测位置、分支独立及各后端。 | 未验证 |
| 检查点与恢复 | 专用临时目录、诊断标记和原绑定。待测读写中断、磁盘不足、原档保护、下一批与恢复一致性。 | 未验证 |
| 数据与分词 | 保留文档末词、区域、精确片段分母及原文复查。待测长尾、短文本、跨块、来源和摘要。 | 未验证 |
| 分布式与优化器 | 权重与难例错误同次归约，预检分阶段同步。待测空分片、单进程失败、CPU 主权重、Gloo 和 NCCL。 | 未验证 |
| 性能与质量 | 需按填充率、公共段长度、片段基数、候选数和存储介质分层比较。 | 未验证 |

### 4. 新发现问题和风险等级

以下是根据源码评估的风险，未通过运行复现。P1 包括难例非有限被忽略、不同进程在失败后进入不同归约、试写误入正式恢复和裁剪丢失 EOS。分别增加全候选检查与同步、诊断目录隔离及打包边界处理。P2 包括共享前缀时近似平分变化、即时评测回退、重复度高时分块额外开销及读回成本。没有本轮运行证据支持 P0 或 P3 结论。

### 5. 测试结果

只读查阅 Git、WSL 环境清单和源文件，编写代码、文档与用例。未执行验证命令，实际运行用例 0，未收集通过、失败和跳过数。未执行编译、静态检查器、pytest、检查点预检、训练、推理或基准。

待执行的测试源码有 [SFT 裁剪](../../tests/test_sft_eval_padding.py)、[SFT 轨迹](../../tests/test_sft_trajectory.py)、[公共回答前缀](../../tests/test_shared_answer_prefix.py)、[长文上界和发布去重](../../tests/test_bounded_near_overlap.py)、[预检、难例、双进程故障与 CPT 续训](../../tests/test_stage_preflight_sampling.py)。

### 6. 数值正确性

损失、梯度、梯度范数、参数更新、优化器状态、RNG、检查点恢复、评测分数和候选排名均未验证。

### 7. 性能对照

原实现与新实现的吞吐、主机和 GPU 峰值内存、运行时间、同步次数及变化百分比均未测量。分块个数及理论上界不能直接换算成提速。

### 8. 最终结论

**BLOCKED**。第三轮开发已写入工作区，按要求暂缓运行验收。未提交、合并或发布。
