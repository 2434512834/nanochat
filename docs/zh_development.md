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
