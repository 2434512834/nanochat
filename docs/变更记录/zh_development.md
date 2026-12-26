# 中文通用文字训练开发记录

## 修改前基线与验收计划

在 D:/nanochat 的 main 上开发，HEAD 与本地 origin/main 均为 ce3656fa8eedbbd4c56006c91279eadbd35d64ea。未联网更新。初始已有 26 个已跟踪文件改动及多项新增工作，包含 capability_tasks、local_recipe、chat_sft、training_cli、loss_eval、training_cycle、sft_cycle、事实消融、D32 和 BF16 实验。保留现状和既有产物，不重置工作树。项目声明 Python >=3.10、torch 2.9.1、tiktoken 0.11.0。按指示本轮不启动 Python 或探测硬件，之后运行环境为 WSL Linux。

已阅读 AGENTS、回归规范并参考 CALL_CHAIN_AUDIT、MODEL_BYPASS_AUDIT、NON_LLM_CODE_INVENTORY、TEST_REPORT、优化评审和 12 月 13 日优化记录。旧报告仅用于定位路径。

目标为把缺失的可控训练和独立评测接到原生 GPT。已确认 zh_skills 有固定情境、四档精简和人工评审，capability_tasks 与 evidence_records 有配对任务，local_recipe 原先按单行采样，不能保证同组或分段课程顺序。归档控制实验不能直接作为正式 GPT 条件输入。现有按长度评测有单针和组合问题，未提供同一窗口下完整的多类探测与摘要盲评。数据捷径、模型能否泛化均为待验证假设。

预计变更范围和调用链如下。

* data/zh_skills 新增任务和发布模块 → scripts/zh_curriculum → nanochat/local_recipe 及新增课程选择逻辑 → scripts/sft_cycle、formal_plan 或 launch_text → training_cycle → chat_sft → ConversationPacker、监督 mask、GPT、原有优化器和检查点。实体链接另送 evidence_data → evidence_train → evidence_loss。训练与评测数据按分区隔离。
* nanochat/control、gpt、model_config、model_stats、engine，scripts/training_cli、chat_sft 和 eval/loss_eval。选择性开启条件注入，保护关闭路径和历史权重。原始训练阶段、词表、默认注意力、优化器和门槛保持不变。
* scripts/zh_eval → 新的 eval/zh_generation、zh_scoring → checkpoint、Engine、推理搜索、本地 Session、分组统计及人工复核。长文本使用 eval/context_curriculum、独立资源预检和多任务评测入口。配套 runs/zh_*、tests/test_zh_*、tests/test_conditional_embedding、docs/zh_*。

关键风险为组内错标、跨分区近重复、未提交数据游标前移、无有效监督、注入污染相邻会话或 KV、修订看见参考、辅助模式混分、把显存估计误判为能力。高风险路径未验收前不发布。之后在 WSL 分层验收，先对非法输入、空集、边界、重复、配对、篡改和发布失败做单测，再用原生 CPU FP32 做完整前后向、非零有限梯度、参数与优化器更新、连续与断点续训对比、全量与逐 token 推理。随后单独安排 CUDA FP16/BF16、累积窗、跨流、NCCL 多卡、KV 分块及实际后端、固定输入性能对照、真实训练和开放盲评。所有实际运行均按本轮指示暂缓。

## 第一阶段交付

工程入口与配置详见 [使用说明](../数据与中文能力/zh_training.md)。本表中的 INTEGRATED 指已编写正式路径的调用和参数衔接。模型能力、运行结果和所有训练结论均为 NOT VERIFIED。

| 需求 | 原有能力 | 本次开发和接入 | 工程状态 |
|---|---|---|---|
| P0-01 文字 | zh_skills 编辑、精度题 | 19 类操作，参数化长度、字库、前后置与噪声，JSON 和长串留出 | INTEGRATED |
| P0-02 指令 | composition 和固定指令题 | 同原文七联组，变表达与输入格式、否定、顺序交换、组合外推和联合得分 | INTEGRATED |
| P0-03 实体 | 绑定、evidence 的来源和组合监督 | 六类属性三联反事实，单独实体监督，来源对照，偏好负例，位置沿用真实 BPE 映射 | INTEGRATED |
| P0-04 控制 | 四档精简与归档适配器 | 原生指令基线及可关的四档条件嵌入，训练、损失评估、检查点、普通 KV 增量生成和前缀缓存。情绪语气用指令 | INTEGRATED，特殊推理入口 PARTIAL |
| P0-05 概念 | 词义和基础分类 | 直接分类、上下位链、未见实例迁移及多义辨析独立标注 | INTEGRATED |
| P0-06 记忆 | 多轮固定题 | 事实更新与历史值、多人物、约束、指代、澄清及真实历史和标准历史分报 | INTEGRATED |
| P0-07 推理 | 组合、过程与验证器 | 运算、错步定位、多跳、集合、条件、归纳、反事实，分开记答案、步骤、证据和格式 | INTEGRATED |
| P0-08 可靠性 | 资料、拒答、事实复核 | 闭式六类资料场景、引用、过拒与可回答性校准。开放语义需复核 | INTEGRATED |
| P1-01 中文自然语言 | 语言、写作与人工盲评 | 14 类情境，保真和长度诊断与人工质量判断分离 | INTEGRATED |
| P1-02 长文本 | 原生 RoPE、CPT 和按长度探针 | 八档配置、资源计划、单针与多针、绑定、更新、跨文档、短窗回退和摘要复核 | IMPLEMENTED，实机覆盖 PARTIAL |
| P1-03 纠错 | 有限候选搜索 | 初答、重排、公开条件检查、局部反馈、预算和停止，统计改对、改错与额外调用及 Token | INTEGRATED，真实计算成本 NOT VERIFIED |
| P1-04 工具 | 本地 Session 与 Agent 路由 | 只读模拟、调用参数和异常、权限与缺参、闭环观测、顺序和目标分开记录 | INTEGRATED |
| P1-05 代码 | 隔离执行和代码题 | 八类练习、跨文件理解、函数与修复隔离用例，其余开放输出供复核 | INTEGRATED，执行 NOT VERIFIED |

## 本轮文件和调用范围

下列“新增”相对修改前工作区而言。原来已有的未跟踪文件仍列为增量修改。本次不用替换原有模型、训练入口、正式数据或历史实验。工作期间原有配方和启动器也存在并行改动，其他工作区内容不计入本轮交付。

| 分类 | 文件 | 主要职责 |
|---|---|---|
| 新增数据 | data/zh_skills/curriculum.py、data/zh_skills/zh_text.py、data/zh_skills/zh_dialogue.py、data/zh_skills/zh_reason.py、data/zh_skills/publish.py | generate_group、任务语义、generate、publish、training_rows 和辅助视图 |
| 新增训练 | nanochat/training_routes/zh_curriculum.py、nanochat/control.py、scripts/zh_curriculum.py、scripts/zh_post.py | group_order、指令级别提取和对齐、冻结配方、近重审计、后训练编排 |
| 新增评测和微型入口 | eval/zh_scoring.py、eval/zh_generation.py、eval/zh_context.py、scripts/zh_eval.py、scripts/zh_matrix.py、scripts/zh_context.py、scripts/zh_smoke.py | score_turn、summarize、evaluate_episode、summary_case、单项与矩阵生成、硬件预检、CPU 微型链路 |
| 新增配置 | runs/zh_smoke.json、runs/zh_formal.json、runs/zh_post.json、runs/zh_eval.json、runs/zh_context.json | 数据规模、任务权重、课程、回放、阶段门槛、正式评测与长文本配置 |
| 新增测试 | tests/test_zh_task_groups.py、tests/test_zh_publish.py、tests/test_zh_eval.py、tests/test_zh_context.py、tests/test_conditional_embedding.py | 数据与分区、冻结和续训、计分器、上下文、注入与 KV 路径 |
| 新增文档 | docs/变更记录/zh_development.md、docs/数据与中文能力/zh_training.md、docs/数据与中文能力/zh_tasks.md、docs/数据与中文能力/zh_control.md、docs/数据与中文能力/zh_eval.md | 本记录、命令、数据契约、条件选项和评测协议 |
| 修改模型 | nanochat/gpt.py、nanochat/model_config.py、nanochat/model_stats.py、nanochat/engine.py、nanochat/runtime_consistency.py | GPT 配置、初始化、优化器分组、参数量、forward、generate、KV 与前缀身份和运行时契约 |
| 修改训练 | nanochat/local_recipe.py、nanochat/training_routes/evidence_data.py、scripts/evidence_train.py、scripts/chat_sft.py、scripts/training_cli.py、scripts/stage_train.py、scripts/chat_rl.py | 配方数据源和 build 路由、链接选择、SFT 打包控制和统计、无条件后训练冻结额外表 |
| 修改启动和编排 | scripts/sft_cycle.py、scripts/training_cycle.py、scripts/formal_plan.py、scripts/launch_text.py、scripts/stage_pipeline.py | bind、validate、prepare_zh_tokenizer、complete、计划参数透传、数据与父 checkpoint 身份检查 |
| 修改推理与评测 | scripts/chat_cli.py、eval/loss_eval.py、eval/context_curriculum.py | 控制级别、留出集损失、额外探针及独立门槛 |

## 风险和新发现

| 编号 | 级别 | 原因与影响 | 开发处理 | 后续验收 |
|---|---|---|---|---|
| ZH-01 | P1 | 按行取样可能拆散事实交换与指令对照，同一内容可能被多次暴露 | 专用整组顺序、显式回放与曝光上限，复用原生配方摘要、游标和监督统计 | test_zh_publish，真实 SFT 中断重放 |
| ZH-02 | P1 | 新目录自动训练 Tokenizer 可能让事先按既有快照冻结的配方无法回放 | 中文完整周期优先核对绑定快照，核对词表后原子放入全新目录，拒绝错误快照 | test_full_cycle_copies_only_the_bound_tokenizer，完整启动器 |
| ZH-03 | P1 | 控制错位或前缀缓存复用可能让文档间串档，新增参数在无条件训练中可能无梯度 | 隔离会话，前缀区分级别，后续无条件入口冻结表，恢复保留架构和统计契约 | test_conditional_embedding，真实分布式与续训 |
| ZH-04 | P1 | 共享追问、标签和预置工具结果可能影响评测 | 分区追问去重，推理只使用可见信息，自历史与标准历史分离，Session 现场执行 | test_zh_task_groups、test_zh_eval，跨库近重和盲评 |
| ZH-05 | P1 | 只核路径无法发现编排与执行之间的数据替换 | 在既有阶段准入前比对可选的父 checkpoint ID 和各视图的字节摘要 | test_formal_post_views_pinned_before_training，整链路故障注入 |
| ZH-06 | P2 | 只看配置无法判定上下文有效长度 | 元设备估算，运行前检查可用显存和 checkpoint 长度，分开记录理解、摘要与回退 | test_zh_context，实际长度逐档验收 |

## 历史回归与验证状态

| 风险类别 | 相关路径与计划检查 | 结果 |
|---|---|---|
| CUDA 流与生命周期 | 控制索引 H2D、预取和重试、空 rank、Graph 缓冲区 | NOT VERIFIED |
| 数值稳定 | FP32 参考、FP16/BF16、极值和非有限输入、有效梯度和真实更新 | NOT VERIFIED |
| 训练正确性 | BASE、MID、SFT、后训练实入口，零监督、累积归一化、掩码与配方份额 | NOT VERIFIED |
| 采样和边界 | EOS、长度预留、超窗、候选终止和多轮历史 | NOT VERIFIED |
| KV 和注意力 | MHA/GQA、完整与分块、控制切换、实际后端及分页缓存 | NOT VERIFIED |
| Checkpoint | 旧模型兼容、身份漂移、中断、优化器、学习率、RNG、数据游标 | NOT VERIFIED |
| 数据和 Tokenizer | 组、模板、实体、近重、版本、摘要、发布中断和 BPE 跨界 | NOT VERIFIED |
| 分布式与优化器 | NCCL 多卡、梯度缺失、分片回写、跨 rank 一致和恢复 | NOT VERIFIED |
| 性能与质量 | 同一设备、输入和后端下的吞吐、耗时、显存与 CPU/GPU 利用率对照 | NOT VERIFIED |

本轮只读取附件、规范、源码与 Git 基线并编辑工作区。按“先开发完成，暂不验证”，没有执行验证命令，测试执行数为 0，通过、失败和跳过数均无运行报告。未运行 Python、静态检查、数据生成、预检、短训、评测或长期实验，未启动后台任务、外部 API 或云资源。无实际 WSL、GPU、CUDA、PyTorch 版本采样。Loss、梯度、范数、参数更新、优化器状态、RNG、恢复、吞吐、显存和时间变化均为 NOT VERIFIED。

## 尚未完成或需要单独验收

1. 工程运行与模型能力都没有实测。数据来自有限题型，未作全语料近重复审计。不能推断真实中文开放问答、泛化、长期稳定性或对比其他模型的结果。
2. 条件嵌入只覆盖四档精简，其他风格用文字指令。分页 KV、连续批处理、线上服务和独立候选排序入口尚未加入条件参数。外部模型不使用本表。单设备 evidence 路由不适用于 DSA 等非原生密集注意力。
3. 长度分档、RoPE 参数和显存估算只用于规划。完整训练、推理、实际理解和长时间资源稳定性分开验收。未导入真实长文语料。高级训练依赖既有教师、语料、预算或合格主干，未启动。
4. 约束解码仅屏蔽协议控制符。额外计算记录调用数和 Token 数，实际 FLOPs 和费用未测。工具为只读本地环境，训练奖励按原生 Session 成功条件判断，评测另计顺序。隔离器未运行。自然语言质量、长文摘要和开放事实可靠性待人工盲评。

**最终验收状态为 BLOCKED。** 用户已暂缓验证，尚未满足关键验收条件。没有 SMOKE PASS、模型能力达标或可以发布的结论。
