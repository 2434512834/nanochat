# Instruction SFT 的 CoT 与过程监督联合训练设计

审计范围为当前工作树 `main@431a8debde10`，含工作树已有变更。2026-12-09 在 WSL 上验证。本文覆盖附件的阶段 A，并纳入后续明确的 Step-level Supervision 要求。

实施后的训练入口和本地验证记录见 [使用说明](docs/training/capability_sft.md) 与 [本地验收](outputs/cot-process-sft-local-20261209/RESULTS.md)。以下保留实施前的审计结论和设计依据。

## 一、结论

**三种 CoT 今天就能放进同一个 Instruction SFT 任务。** Zero-shot 和 Few-shot 是提示方式，Structured 是输出方式。用 `--sft-mixture-config` 加入四种组合，统一通过 `reasoning_content` 训练推理文本，通过 `content` 训练最终答案。Few-shot 示例放在 user 或 system 内容中，示例 token 的 CE mask 为 0。现有 `sft_options.source` 可以标记组合来源。

**带过程监督的联合 SFT 可实现，当前 SFT 入口还缺这条训练链路。** 目前的独立 PRM 用步骤标签学习评分，`chat_rl --prm-credit-assignment step` 把评分用于后续 RL。SFT 的 `--outcome-supervision-weight` 对 gold answer token 的 CE 加权。目标方案由 SFT 入口完成，在同一个更新窗口内以步骤标签的 BCE 和正确推理轨迹的 Token CE 共同更新一套 GPT。[SFT 更新](scripts/sft/chat_sft.py) · [独立 PRM](scripts/prm/chat_prm.py#L409) · [RL 步级奖励](scripts/rl/chat_rl.py#L1378)

| 项目 | 当前工作树 | 联合 SFT 的验收项 |
| --- | --- | --- |
| Zero-shot CoT | 支持指令加正确推理目标 | 不带示例的提示可以生成推理和答案 |
| Few-shot CoT | 支持在 user 或 system 放示例 | 示例只有输入上下文，待解题的 assistant 推理和答案才产生 CE |
| Structured CoT | 四个段落可作为推理文本训练 | `[理解] → [计划] → [推理] → [检查]` 有可验证的结构，并可同时用 `<step>` 包裹每一步 |
| Process Supervision | 已有独立 PRM 和可选 RL 奖励 | SFT 的 Process BCE 梯度进入同一 GPT 主干 |
| Step-level Supervision | 独立 PRM 对截至某步的前缀评分 | 每个有标签步骤对应独立的预测位置和 BCE 项，并报告逐步结果 |

本设计中，**Process Supervision 定义辅助训练目标，Step-level Supervision 定义该目标的监督粒度**。例如同一条推理可以有 `正确 → 错误 → 发现错误 → 修正` 四个标签。每一步有自己的预测和损失，按有效步骤归一化得到 `L_Process`。正确 CoT 样本中的各步及最终答案照常计算 CE。采用一套步骤标签和一项步骤 BCE，避免同一份监督信号被重复计算。

## 二、现有实现与缺口

| 核查项 | 源码结论 |
| --- | --- |
| 数据入口与选项 | `LocalSFT` 读取本地数据并调用 `normalize_record()`，支持 `messages`、ShareGPT 别名和 prompt/completion。`messages` 支持 assistant 的 `reasoning_content`。`sft_options` 当前只允许 `source` 和 `truncation`，附件的 `cot_prompt_mode`、`cot_output_format` 会被拒绝。训练记录只保留规范化字段，任意顶层元数据无法作为可靠的训练来源标识。[LocalSFT](tasks/local_sft.py#L9) · [选项白名单](nanochat/post_training/sft_records.py#L43) |
| ChatML 和目标掩码 | ChatML 将 `reasoning_content` 串在 `<think>` 与 `</think>` 之间，将 `content` 串在其后。assistant 正文、模板和结束符均被监督，user、system、tool 返回和 padding 被掩蔽。历史 assistant 示例也会受监督，首版把 Few-shot 示例放到 user 或 system。SFT 将 mask 随目标右移并令掩蔽位置为 `-1`。[ChatML](nanochat/protocol/chatml.py#L139) · [右移目标](scripts/sft/chat_sft.py#L1539) |
| 组合提示与步骤协议 | `<think>` 和 `</think>` 使用现有控制 token。`<answer>` 和 `<step>` 使用普通文本标记。`with_reasoning_instruction()` 目前用 `structured=not process_steps`，启用步骤提示即关闭四段结构。Strict 步骤解析要求 `<think>` 中所有正文都位于完整 `<step>` 块内。现有解析器可以处理块内的四段标签，提示构造还需支持同时启用二者。[词表](nanochat/tokenizer/tokenizer.py#L48) · [提示](nanochat/post_training/reasoning.py#L186) · [步骤解析](nanochat/post_training/process_reward.py#L396) |
| 混合与覆盖 | JSON mixture 独立配置 train/val、种子、权重和虚拟 epoch。`examples` 按样本权重抽取，`effective_tokens` 用权重除以该源估算的有效目标长度，调整样本抽样概率。WeightedTaskMixture 有放回抽样。当前工作树能在 `data_source_mix` 中记录逐源的已抽样、已消费、装箱 token 和有效 assistant token。汇总仍需稳定的局部样本身份来算去重覆盖率，并按输入区域统计 Few-shot 示例的开销。设置全局 `seed` 也会让没有显式权重的验证集走有放回分支，四组合能力评测宜用各自固定的留出清单。[抽样](tasks/sft_mixture_config.py#L253) · [权重解析](tasks/sft_mixture_config.py#L385) · [逐源统计](scripts/sft/chat_sft.py#L214) |
| Packing 与分母 | SFT 默认一行一个会话，可关闭隔离以启用 best-fit 整会话装箱。同一行拼接多个会话时，assistant loss mask 只控制 loss，GPT 的因果注意力仍可看到行中较早会话。保留默认隔离作为联合模式基线。现有 CE 逐 micro-batch 用 `sum`，在更新窗口聚合全局有效 assistant token，并在梯度同步前缩放。[Packing](scripts/sft/chat_sft.py#L166) · [默认隔离](scripts/sft/chat_sft.py#L575) · [梯度缩放](nanochat/post_training/rl_objective.py#L328) |
| GPT 前向 | `_forward_impl()` 求主干隐藏状态后直接计算 LM loss 或 logits。`hidden_states()` 又执行一遍主干，并返回最终归一化状态。两头共享一次主干前向可实现，当前接口需要增加可选的步骤位置读取或前向结果分支。LM Head 的投影已经做最终归一化，新增分支应保持各头的归一化语义。[GPT 前向](nanochat/model/gpt.py#L588) · [隐藏状态](nanochat/model/gpt.py#L738) · [LM 投影](nanochat/model/gpt.py#L482) |
| PRM 数据、训练与评测 | `normalize_process_records()` 把有标签步骤展开成累计推理前缀，`unverifiable` 跳过标签且保留上下文。`ProcessStepBatch` 和 `build_process_step_batch()` 复用偏好数据渲染，候选目前通常进入 assistant `content`。`ProcessRewardModel` 按 `targets >= 0` 取最后位置，再用线性头和 BCE 训练。联合路径的步骤用 `<think>`，而且 CE targets 全部掩蔽，因此需要独立的位置字段。PRM 已有 accuracy、AP、Precision、Recall、Brier、ECE 和首错定位统计。[标签与展开](nanochat/post_training/process_reward.py#L143) · [PRM 模型与池化](nanochat/post_training/process_reward.py#L69) · [批次与 BCE](nanochat/post_training/process_reward.py#L314) · [旧渲染](nanochat/post_training/preference.py#L88) · [评测](tasks/prm/prm_eval.py#L24) |
| 数据审计 | SFT 已对本地数据执行审计和内容指纹绑定。独立过程审计 CLI 接收一个文件，报告有标签的步骤分布与单类警告。PRM 训练另做精确 prompt 跨 split 校验。联合入口仍需补原始 `unverifiable` 数、重复／冲突标签和跨 SFT/Process 数据的题族隔离，并对实际载入数据及渲染版本绑定指纹。[SFT 审计入口](scripts/sft/chat_sft.py#L785) · [SFT 泄漏](tasks/sft/sft_audit.py#L345) · [过程审计](tasks/prm/process_supervision_audit.py#L11) · [PRM split 校验](nanochat/post_training/process_reward.py#L228) |
| 优化器与同步 | AdamW 的 GPT 参数显式分组，Muon 根据 Transformer 矩阵形状分组，其余参数用 AdamW。分组验证检查参数和存储的唯一覆盖。分布式下标准 AdamW 显式平均，Muon 默认由优化器同步，启用全局裁剪时走显式同步并告知 Muon。辅助头需进入同一覆盖检查和同步策略。[优化器](nanochat/model/gpt_optimizer.py#L130) · [梯度平均](nanochat/runtime/training_runtime.py#L129) · [SFT 同步](scripts/sft/chat_sft.py#L1779) · [Muon](nanochat/model/optim.py#L666) |
| Checkpoint 与精确恢复 | GPT 权重按 `model_config` 严格载入。普通 SFT 保存完整模型、optimizer、训练契约、数据指纹、步数及确定性回放游标。numeric 工件契约为固定字段，`best` 由认证指针发布。现有 SFT 精确恢复拒绝 FP16，原因是未保存 GradScaler。联合模式须保存 Head、Process sampler、随机状态和双目标配置，并覆盖 numeric 和 `best` 的完整性检查。[SFT 恢复](scripts/sft/chat_sft.py#L1552) · [保存元数据](scripts/sft/chat_sft.py#L1798) · [严格载入](nanochat/runtime/checkpoint_manager.py#L2330) · [工件契约](nanochat/runtime/checkpoint_manager.py#L1554) · [FP16 限制](scripts/sft/chat_sft.py#L625) |

## 三、联合数据流与逐步标签

| `cot_prompt_mode` | `cot_output_format` | 输入和目标 |
| --- | --- | --- |
| `zero_shot` | `freeform` | 只有题目与逐步推理指令，目标是正确的自由格式步骤与最终答案 |
| `zero_shot` | `structured` | 题目与四段格式指令，目标是正确的四段推理与最终答案 |
| `few_shot` | `freeform` | user 或 system 中有推理示例，目标是新题的自由格式步骤与最终答案 |
| `few_shot` | `structured` | user 或 system 中有推理示例及结构要求，目标是新题的四段推理与最终答案 |

在现有 `sft_options` 白名单增加这两个独立枚举。保留没有这两项的普通 SFT 样本，可同 run 混合普通指令样本。保留 `<answer>…</answer>` 的最终答案格式。`structured` 的四个段落按已有提示顺序，每段可包含一个或多个步骤。需要逐步评测时，结构标签置于块内，例如 `<step>[推理] 5+3=8。</step>`。Freeform 的步骤也可以带 `<step>`，正文保持自由。提示构造将 `structured` 和 `process_steps` 分开控制，兼容旧调用默认行为。训练与验证用同一格式渲染和实际 token 计数，超长 CoT 或步骤前缀明确报告来源和长度。[现有 SFT 选项](nanochat/post_training/sft_records.py#L87) · [ChatML 截断规则](nanochat/protocol/chatml.py#L216)

过程数据以独立 JSONL 和独立采样游标进入同一训练任务。复用 `steps`、`text`、`audit_label`。标签保持 `valid_step`、`detects_error`、`corrects_error` 为 1，`introduces_error`、`propagates_error` 为 0，`unverifiable` 留在历史上下文中且不计入分母。每个有效标签生成一条 `(样本行, 步骤序号, 池化位置, 标签)` 记录。对未给标签的候选保留明确的未知状态。错误候选的 LM targets 全为 `-1`，所以其文本只对 BCE 提供条件。可用问题 ID 关联两个数据池，四个提示／格式变体和同题的 Process 候选须按题族分配到同一 split。按源和规范化题目校验重复和泄漏，也检查 Few-shot 示例来源与留出集的重合。[标签映射](nanochat/post_training/process_reward.py#L30) · [SFT 数据指纹](tasks/common.py#L398)

```mermaid
flowchart TD
    A[四种 CoT 组合与普通指令] --> B[正确推理和答案的 SFT 行]
    C[带逐步标签的过程 JSONL] --> D[独立的候选前缀与步骤位置]
    B --> E[共享 GPT 主干]
    D --> E
    E --> F[LM Head 对 SFT 行计算 Token CE]
    E --> G[Process Head 对标注步骤计算 BCE]
    F --> H[双分母归一化后同一次参数更新]
    G --> H
```

新模式版本化保存过程渲染协议。基准实现以累计前缀作为 Process 行，使用 ChatML 的 thinking 上下文表达 `<step>` 块，在截至当前步骤的实际输入 token 上池化。过程行无需追加答案。使用显式标签位置，保留后续步骤不可见的因果语义，覆盖中文 UTF-8、BPE 边界、普通 `<step>` 标记和 padding。若后续把同一轨迹的多个标签压到一行，逐步对照独立前缀版的输入位置和 logits，再验收跨块 token 边界及显式分支 `prefix`。旧版独立 PRM 保留其原有 `content` 渲染和 checkpoint 协议。

## 四、联合前向、Loss 与优化器

1. 默认关闭联合模式。开启时显式提供本地 Process train/val、`loss_weight`、可调 `process_head_lr` 和可选 `pos_weight`。训练集要求有效正负两类，单类验证集的双类指标记为空，完整能力验收使用覆盖两类的独立留出集。权重由消融决定。
2. 同一 micro-batch 可按行放入 CoT 样本和 Process 前缀。GPT 主干前向一次，沿用原 LM loss 路径处理 SFT 行，从选定位置拿到归一化隐藏状态供轻量 FP32 Process Head 使用。Process 行可从 LM 投影中剔除，避免为纯 BCE 行分配大词表 logits。先测试现有 CE 后端与激活检查点的兼容性。若混合行造成过多 padding 或显存压力，可为 Process micro-batch 调用一次仅隐藏状态的前向，在同一 optimizer 更新中和已有 CE micro-batch 合并。以峰值显存及实测吞吐决定执行路径。[GPT](nanochat/model/gpt.py#L711) · [CE 实现](nanochat/model/gpt_loss.py#L267)
3. 提取既有 PRM 的线性评分与 BCE 逻辑供两条路径使用。现有头权重全零，第一个仅 BCE 的 backward 对主干梯度为零，头收到更新后主干才有梯度。联合新头可使用受种子控制的小幅非零初始权重，使第一个联合窗口可以验证主干梯度。旧 PRM 初始化语义按原版本保留。[Process Head 初始化](nanochat/post_training/process_reward.py#L72)

$$
L_{\text{total}} = \frac{\sum \mathrm{CE}}{N_{\text{assistant}}}
+ \lambda_{\text{process}}\frac{\sum \mathrm{BCE}}{N_{\text{labeled steps}}}.
$$

先准备本次累积窗口的轻量批次描述，按实际消费的 assistant 目标与有效步骤分别计数，在前向／反向前汇总全局分母。对于 `R` 个 rank，并沿用一次跨 rank 梯度平均，本地每个 micro-batch 的两个 numerator 分别乘 `R/N_assistant` 和 `λ × R/N_labeled_steps` 再反向。两项叠加后直接走一次同步、有限性检查、裁剪和 optimizer step。现有 CE 更新末尾的 token 缩放只适用于旧的 CE 单目标路径。全局 CE 分母为 0 按现有规则拒绝；启用正权重时，全局步骤分母为 0 的窗口须在优化器更新前同步报错并报告数据原因。单 rank 无步骤但其他 rank 有标签时，为辅助头产生显式零梯度，保持各 rank 参与同一组 collective。

将 Process Head 参数作为独立 AdamW 组，只注册一次。AdamW 和 Muon 都保留原 GPT 参数组及组顺序。为头参数设置 `initial_lr`，接入现有 scheduler。初始化时用 GPT 原组载入 Base/SFT 的兼容 optimizer 状态，再追加头组并令头状态从零开始。联合精确恢复时先构造完整组，再严格载入。缩放、梯度同步、裁剪、非有限检查和清零都覆盖联合参数，且跨 rank 只平均一次。Muon 的内置同步与预先显式平均须沿用既有互斥的调用方式。未验证多 rank 梯度与恢复前，允许先在联合模式单卡验收并显式拒绝联合多 rank 启动，普通 SFT 的多卡入口照常使用。[参数覆盖](nanochat/model/gpt_optimizer.py#L67) · [Warm start](scripts/sft/chat_sft.py#L1088) · [同步和裁剪](scripts/sft/chat_sft.py#L2165)

## 五、Checkpoint 兼容方案

- `model_*.pt` 继续只保存符合现有 GPT 键和形状的权重。训练辅助状态另存并获 SHA-256 认证，绑定到同一步的 numeric 工件清单和版本化 `best` 指针。沿用现有提交边界，先写不可变工件并校验摘要，再提交 metadata／指针。为包含辅助工件的清单版本保留旧版清单读取。推理载入只需 GPT 工件。[numeric 发布](nanochat/runtime/checkpoint_manager.py#L1955) · [best 发布](nanochat/runtime/checkpoint_manager.py#L1815)
- 联合训练工件保存 Process Head、完整 optimizer 状态、已应用更新数及 scheduler 恢复所需状态、SFT 回放和 Process sampler 游标、Python 与 Torch CPU/CUDA RNG，以及适用时的 GradScaler。训练契约绑定父 checkpoint、tokenizer 指纹、两个数据池的 split 指纹、CoT 混合配置、两个损失分母的统计口径和 Process 渲染协议版本。仅联合模式写入辅助配置和状态字段，普通 SFT 继续按原有训练契约进行精确恢复。
- 从现有 Base 或 SFT 权重初始化属于新训练 lineage。精确 resume 校验所有工件与配置，Head 缺失或篡改须拒绝恢复；联合关／开切换用新 lineage。沿用旧版普通 SFT 和独立 PRM 的读取器。BF16／FP32 优先验收，FP16 精确恢复依赖 GradScaler 保存和回放测试。

## 六、复用与最小改动范围

| 处置 | 模块 |
| --- | --- |
| 直接复用 | `tasks/local_sft.py`、ChatML 的推理和 mask 路径、JSON mixture 的配置与采样、逐源日志、GPT 的 CE 后端、`normalize_process_records` 的标签逻辑、PRM 排序与校准指标、`behavior_eval` 的验证器 |
| 扩展接入 | `sft_records.py` 增加两个枚举。`reasoning.py` 组合结构和步骤格式。`sft_mixture_config.py` 与 SFT loader 在现有来源归因上补原始样本身份。`scripts/sft/chat_sft.py` 接入配置、双分母、日志与恢复。`gpt.py` 提供可选共享隐藏状态。`process_reward.py` 提取共用头与 BCE。`gpt_optimizer.py`、`checkpoint_manager.py` 支持辅助组和认证工件。评测按独立留出清单分四组。 |
| 建议新增 | 一个 `nanochat/post_training/cot_process_sft.py` 联合数据适配模块，承接过程前缀渲染、独立步骤位置、sampler 状态及联合窗口统计；一组本地混合配置示例和针对性的集成回归，沿用现有 SFT 入口 |

## 七、验收与风险

- **监督正确性。** 对四组合检查规范化、示例 mask、四段／步骤共存；对正确、错误、发现、修正、不可验证逐步检查预测位置与分母。用真实 GPT 前向和 backward 验证 BCE 只进入 Process Head 与共享主干，错误候选的 LM CE 为零。分别验证 CE 与 BCE 两种分母、共享参数梯度、独立学习率、空标签与非有限值拦截。
- **数值与恢复。** 用同样本比较整批和拆成 1／2／4 个 micro-batch 的 loss、梯度及更新；多 rank 用不等有效 token／步骤数验证一次平均。分别验收 AdamW、Muon、BF16，验证联合连跑与中断续跑的模型、Head、optimizer 和双采样顺序。损坏或缺少辅助工件做失败用例，旧 SFT、旧 PRM 和推理载入做回归。
- **覆盖与能力。** 按组合记录可用样本、实际抽样、训练消费、去重覆盖率、有效 assistant token、输入 token 和格式失败。对相同留出题分别评估四种组合，报告最终答案、逐步正确率、全部步骤正确率、首错定位、格式和跨表述稳定性。Process Head 的 Accuracy、Precision、Recall、F1、AP、Brier、ECE 记录在独立分类评测，复用现有 PRM 指标并补 F1。自由生成继续用现有验证器，补充分组和逐步分母。[生成评测](tasks/sft/behavior_eval.py#L40) · [区域损失诊断](scripts/evaluation/sft_region_loss.py#L34)
- **消融和性能。** 从同一父 checkpoint 用相同四组数据、CE token 预算、种子和留出集比较 A（CoT CE）与 B（CoT CE + Process BCE），两组保持相同的答案 CE 权重。报告 3090 BF16 峰值显存、每步时间、吞吐及额外 Process 样本开销，同时记录答案、步骤和通用对话结果。Few-shot 上下文长度、长前缀的重复计算、标签噪声与单类数据会影响结果，需用同条件对照判定收益。

### 本次执行证据

- WSL Python 3.10.20。实际设备为 RTX 4060 Ti，`nvidia-smi` 报告 16,380 MiB。此次审计使用 CPU 回归，RTX 3090 的 BF16、显存与吞吐验收待实施后实测。
- SFT mixture、ChatML、PRM 步骤协议、数据审计契约和训练监督回归共 **68 项通过，另有 4 个子用例通过**。SFT CLI 已实查 `--sft-mixture-config`、两种权重单位和本地数据参数。
- 同一个现有 `chat_sft` 入口在 WSL CPU 上以固定种子训练合成四组合数据，保存 4 步 checkpoint。共消费 16 个 micro-batch、1,440 个有效 assistant 目标 token，LM Head 权重发生变化，4 个更新窗口的输入和目标批指纹与回放一致。四种组合按上表顺序的实际消费数为 5、4、3、4，各自贡献 250、520、150、520 个有效 token。日志另计了一个已抽样、尚未消费的 Few-shot Freeform 预取记录。Few-shot 示例处在 mask 为 0 的 user 区。样本有放回，覆盖证据来自合成数据。
- 独立 PRM 探针用正、负和 `unverifiable` 三个步骤测试。BCE 只收到一正一负两个标签，未知步骤留在后续前缀。零初始化头的首次 BCE 反传对主干梯度为零，更新头后再次反传观察到主干的非零梯度。
- 独立数值探针用真实 GPT 混合四行，覆盖 6 个 CE token 和 3 个步骤标签。两个目标共享一次主干前向，步骤 BCE 单独反传时主干和 Process Head 均有梯度。保持双分母固定，按 1、2、4 个 micro-batch 执行时，联合 loss、梯度与 AdamW 更新在探针设置的 `rtol=1e-5`、`atol=1e-6` 以内一致。此探针验证算法可行性，联合训练入口和恢复仍是后续开发项。
- 256 token 的试跑按 `truncation=error` 拒绝了一个需 260 token 的 Few-shot Structured 验证行。将上下文提高到 320 后完成该训练探针，表明此类样本需要按实际 tokenizer 长度检查。

本次交付为阶段 A 源码审计与设计。正式联合训练、RTX 3090 性能测试和生成能力消融属于后续验收。
