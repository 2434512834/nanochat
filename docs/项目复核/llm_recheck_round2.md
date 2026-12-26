# 文字模型清单第二轮开发

## 修改前记录

在[首轮逐行核对](llm_recheck_development.md)基础上继续。已读[防复发规范](../regression-audit-policy.md)和相关历史记录。原表及其超链接只作线索。本轮从已定位的源码、项目当前调用链和现存配置出发，收益均待实测。

- 基线为 `main@969605f505095606950f5ed4fa35be52d92606be`，本地与 `github/main` 差异 0/0。计划阶段按 Git 默认目录折叠计有 112 个已修改文件和 123 个未跟踪条目，已有首轮及其他在途改动。只做针对性编辑，不回退、清理或提交工作区。
- 沿用首轮的只读环境记录。WSL2 Ubuntu 24.04.1，Linux 6.18.58.1，Python 3.12，Torch 2.9.1+cu128，CUDA 12.8.90，Triton 3.5.1，RTX 4060 Ti。按要求本轮仅开发，暂不执行验证。下述验收均留给后续 WSL Linux 环境。

### 路径、风险和验收计划

1. 第 110 行 [DPO 合批前向](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/trainers.py#L210-L217)。`scripts.chat_dpo` → `scripts.stage_train` → `stage_options`、`stage_prefetch` → 训练、难例和评测共用的 `training_routes/objectives.py` → GPT → `completion_logps` → `preference_loss`。目前两侧各调用一次主干。拟给离线稠密模型增加可选合批，保留独立因果序列和已移位监督标签，跳过无效投影，缓存仍按原回答独立计分。风险包括右填充成本、精度差异、路由、跨样本污染和错误归一化。对照等长、不等长、间断监督和 EOS 的四种成对目标、缓存、梯度、更新、恢复与真实入口。
2. 第 149、180 行 [Qwen2 隐藏行选择](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen2/modeling_qwen2.py#L458)。`eval.base_eval` → `eval/base_eval.py` → `eval/core_eval.py` 任务与样本评分。已有逻辑先算整段词表再选区间。拟仅为目标的前一位置做词表投影。需对照三类 CORE 任务、首末位置、不同候选长短、并列及非有限值，核对分布式失败传播和最终指标。
3. 第 111 行 [MiniLLM 回复区间](https://github.com/microsoft/LMOps/blob/main/minillm/minillm/losses.py#L126) 的后续本地优化。`scripts.stage_train` → `objectives.make_objective` → 单教师、混合教师或自蒸馏投影 → `training_routes/distillation.py` → `stage_objectives.active_distillation_loss`。小 K 的教师全量输出跨学生前向存活。拟提前整理已有 Top-K 目标，仅在可节省存储时采用，保留学生全词表分母和教师归一化顺序。需覆盖临界 K、并列、温度、非有限、教师隔离、尾部梯度及显存峰值。
4. 第 33 行 [BigCode permute](https://github.com/bigcode-project/Megatron-LM/blob/multi-query-attention/megatron/data/gpt_dataset.py#L726)。`training_cli/base_train` → `dataloader`，以及 `mid_train` → `stage_options/stage_train` → `training_routes/fim.py`。现有 FIM 仅前缀优先，CPT 以词元数代替可切分性。拟让后缀优先可选，复用切分条件和补全模板，绑定续训设置。需核对 UTF-8 截断、分隔符、容量、标签、零概率 RNG、恢复时的下一批和端到端补全。
5. 第 146 行 [同文档衍生样本](https://github.com/microsoft/LMOps/blob/main/instruction_pretrain/utils/read_compre_pt.py#L5566)。阶段训练、持续训练、清单审计和采矿衍生数据 → `training_routes/admission.py` 的 SplitGuard。现有文档别名检查受会话开关限制，部分投影丢弃来源。计划贯通已有隔离入口与 `training_ops/recipe_sources.py`，复用稳定文档标识。风险包括局部编号误报、数组漏检和误把语料库标识当文档。验收跨字段、跨阶段、嵌套多文档、空列表、缺省和非法值，核对原始记录与衍生样本。

后续各路径先以固定数据、种子、精度和设备做定向与回归对照，再做真实训练、保存恢复及多卡。数值比较包括 FP32、BF16 的逐项误差、梯度、更新和非有限值。性能需在预热、同步后比较同量有效词元、吞吐、峰值分配与保留显存，记录形状和回退比例。暂不按推算启用任何新训练配方。

### 实施前补充

- 成对前向会改变矩阵形状。若复用逐条参考缓存，策略和参考分数舍入路径不同，初始平局可能改变。因此本轮将两种选项互斥。新增 `training_routes/preference.py` 的合批评分和 `stage_objectives.py` 的分侧求和，原缓存路径不改。
- 文档检查还涉及 `pipeline_audit.py` 的开发集、本地 SFT 投影，`session_audit.py` 的 Parquet 字段，`mining.py` 的衍生输出和 `training_ops/quality.py` 的离线审计。原审计把来源数组视为无效元数据。拟逐个登记合规来源，保留无效标记及原报告哈希，核对多来源部分重叠，保持不读取未声明来源的规则。
- 混合教师在 `training_routes/teachers.py` 中逐个融合时还有旧概率张量跨下一教师前向存活。拟在无梯度范围只复用新建的对数概率缓冲，保证不写教师原始输出。补充任务路由、极端权重、不同精度和只读别名的独立对照。另在 `scripts/launch_text.py` 的 plain 配方关闭 FIM 时同步清除条件概率，避免构造矛盾参数。

## 开发交付记录

### 1. 修改摘要

| 原表行 | 使用方式 | 本轮行为 |
|---|---|---|
| 110 | `scripts.chat_dpo --batch-preference-pairs` | 可选。离线 DPO、IPO、SimPO、ORPO 将较短输入右侧补齐，一次主干处理两条独立序列。按原标签收集有效片段，执行一次词表投影和 CE，分别求和。需要参考时对冻结参考也使用这条路径。 |
| 149、180 | `eval.base_eval --eval core --core-project-scored` | 可选。独立 CORE 评测保留完整输入，只投影每个候选实际计分位置的前一隐藏行。多选、schema 和语言建模共用，报告文件名增加 `_core_project_scored` 后缀。 |
| 111 | 原已启用 `--kd-active-only --kd-loss topk` 的同词表蒸馏 | 自动。先完成教师对齐和混合，仅在压缩目标更小时提前提取 Top-K，再算学生。混合教师也复用自身的 FP32 融合缓冲。此为本地内存优化，上游只提供回复区间评分的线索。 |
| 33 | BASE、CPT 的 `--fim-spm-rate`，MID 的 `fim_spm_rate` | 可选。默认 0。命中 FIM 的可用样本才按指定概率选后缀优先。CPT、MID 预检改用真实的 UTF-8 切点和容量条件，整库无可用窗口时提前拒绝。 |
| 146 | 已启用的 SplitGuard、全流程清单审计、本地配方和离线质量审计 | 自动。把原文和衍生样本的显式文档标识放在同一集合中比对，来源数组逐个登记。保留挖掘、训练、验证之间的来源字段。 |

### 2. 影响范围与使用边界

- [成对评分](../../nanochat/training_routes/preference.py) 对两侧分别保留 EOS 和多轮回答，工具观察只作为上下文。已跳过全部无监督位置，因此同时指定 `--skip-prompt-logits` 不会再裁一次。保留 `--flat-completion-ce` 选择。在线偏好、KTO、MoE、专家并行和非零参考缓存不支持此开关。新设置进入阶段恢复契约，关闭时省略。若两侧输入长为 A、B，主干要处理 `2 × max(A,B)` 个位置，长度差很大时先保留原路径。
- [CORE](../../eval/core_eval.py) 要求本地模型提供 `logits_mode="hidden"` 与 `_project_logits`。参照原后端的上下文限制，输入词元在主机检查，分布式任务检查评分模式。未更改 BASE 训练中嵌入的 CORE 调用或 BPB 路径。
- [蒸馏](../../nanochat/training_routes/distillation.py) 仅在软目标启用且 `12 × K < 教师输出每元素字节数 × 词表大小` 时提前压缩。比较的是跨学生前向存活的单行目标字节数，未计临时张量与分配器。教师仍先算全词表 FP32 对数概率，再选 K 并在 K 内归一化。学生仍使用全词表分母、原温度和硬标签权重。大 K、未预选位置和异词表路线不使用提前压缩。[混合教师](../../nanochat/training_routes/teachers.py) 的缓冲复用也适用于原有其他混合目标。
- [补全](../../nanochat/training_routes/fim.py) 示例参数 `--fim-rate 0.25 --fim-spm-rate 0.5` 表示先按 0.25 抽取 FIM，再在可切分的命中样本中按 0.5 抽取 SPM。示例比例不代表上游实际配方。MID 在 `objective="fim"` 的阶段中设置。推理可用 `FillMiddle(tok, limit, 0).completion_prompt(tok.encode(prefix), tok.encode(suffix), spm=True)` 生成含 BOS 的提示。顺序为前缀标记、后缀标记、后缀、中段标记、前缀，接着生成中段与本地结束标记。BASE 对重排后的完整文档做下一词元训练，CPT、MID 仅监督中段和结束标记。预检不保证每个批次都命中。启用后改变采样轨迹，恢复必须沿用原设置。默认 0 不增加随机抽取。
- [来源隔离](../../nanochat/training_routes/admission.py) 识别顶层和 `agent_metadata` 下的 `document_id`、`source_document_id`、`source_document`。后者接受标识列表，允许空列表。整数 0 有效，字符串去首尾空格，布尔、空白或无效列表项会被拒绝或标为元数据错误。文档编号须在各数据源间稳定唯一，例如 `news-2025/42`。同一集合内的衍生问答可共存。未声明来源时无法据此判断同源，`source_id` 和 `group_id` 不充当文档编号。普通离线蒸馏和偏好训练如需此检查，请启用 `--data-guard reject` 或 `dedup`。本轮没有强制打开原本关闭的检查。Parquet 的顶层文档列由已有会话审计读取。

### 3. 九类历史风险

| 类别 | 本轮处置及待验场景 | 状态 |
|---|---|---|
| CUDA 生命周期 | 成对路径复用既有预取张量。观察多微批、图捕获与教师缓冲释放时机。 | 未验证 |
| 数值稳定性 | 保留全词表归一化及分侧 FP32 损失。对照极端分数、并列、精度和温度。 | 未验证 |
| 各阶段训练 | BASE 与 CPT 的补全监督范围不同。核对标签、四种偏好目标和实际参数更新。 | 未验证 |
| 采样与上下文 | 共享训练及补全提示。核对 UTF-8 字节片段、末词、超限、条件概率和默认 RNG。 | 未验证 |
| KV 与注意力 | 保留两条独立因果输入。需按注意力后端检查右填充和长度变化对有效输出的影响。 | 未验证 |
| 恢复与完整性 | 绑定成对选项、SPM 比例及缓冲重放。对照旧配置、精确中断恢复和变更拒绝。 | 未验证 |
| 数据和分词 | 文档键跨别名共享。核对缺失来源、多来源、Parquet、跨阶段及回放。 | 未验证 |
| 分布式和优化器 | 偏好合批排除专家路由。待测各 rank 设置不同、空分片、异常传播和更新一致性。 | 未验证 |
| 性能和质量 | 需同时记录有效词元和补齐量，比较投影行数、峰值、吞吐、任务准确率和实际补全质量。 | 未验证 |

### 4. 新发现问题与级别

以下按潜在影响分级，尚未运行复现。P1 包括来源键被裁掉导致同源开发集泄漏、FIM 只按词元数检查导致配方可能整库落空，以及混用逐条参考与合批策略改变初始平局。本轮分别补齐来源、共享切分判定和限制冲突选项。P2 包括局部文档编号碰撞、长短不均的补齐成本、低精度候选排名变化和 Top-K 瞬时张量峰值。没有经本轮执行确认的 P0 或 P3 结论。

### 5. 测试结果

仅查阅仓库与上游源码、记录基线、编写实现、文档和用例。按要求未执行任何验证命令，运行 0 个用例，未收集通过、失败、跳过数。未编译、静态检查、训练、推理或跑基准。环境见修改前记录。

新增或扩展的待执行用例包括 [成对差分](../../tests/test_post_training_optimizations.py)、[阶段入口与恢复](../../tests/test_completion_training.py)、[CORE](../../tests/test_core_projection.py)、[Top-K 与混合教师](../../tests/test_kd_topk_projection.py)、[补全和重放](../../tests/test_fim_spm.py)、[文档隔离](../../tests/test_document_isolation.py)、[Parquet 来源](../../tests/test_session_pipeline.py)。

### 6. 数值正确性

损失、梯度、梯度范数、参数更新、优化器状态、RNG、检查点与下一批一致性均未验证。未根据代码推断数值等价。

### 7. 性能对照

原实现和新实现的吞吐、峰值显存、总耗时、变化百分比及质量指标均未测量。位置数量和张量存活条件仅用于说明优化动机。

### 8. 最终结论

**BLOCKED**。第二轮开发已写入工作区。用户要求延后验证，运行正确性和收益均待实测。未提交或发布。
