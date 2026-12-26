# Nanochat 本地文字大模型工程审计

> **历史归档提示**　下文保留当时的启动命令和结果。当前单卡计划请在仓库根目录使用 `bash runs/ampere.sh a100 --plan` 或 `bash runs/ampere.sh a800 --plan`。旧实验子命令请按对应版本复现。

**当前等级 L2。工程定向回归 PASS WITH LIMITATIONS，正式训练与发布验收 BLOCKED。** 已在 WSL 让随机初始化的小模型完成真实训练、恢复、偏好优化和评测。RTX 正式门槛实测拒绝了低分模型。A100、A800 单卡与外部封存评测没有实跑到终点。

## 版本、范围和执行边界

按用户指定仅检查本地文件。未读取远程仓库、分支、提交、工作区状态或历史。以相对路径排序、文件原始字节 SHA-256、两个空格及 LF 形成内容清单，以下为清单本身的 SHA-256。公开论文仅作数值方法及技术路线参考。

|阶段|文件|本地指纹|
|---|---:|---|
|本轮初审 [start](../../outputs/deep_text_audit/start.sha256)|1011|ec916d2c3da385ffff6c8a319cc79e8c2c6438ac1b430af66b63c97fa237e332|
|主回归 [finish](../../outputs/deep_text_audit/finish.sha256)|1020|08f4f15ea068079099488659eda3494c9686320cd6a9b201b24428257fe88c7c|
|交付 [delivered](../../outputs/deep_text_audit/delivered.sha256)|1021|49f020ad08b71d4d9324a026c743f42077efbc42fb5c3023fc793512ee9220b4|

本组 15 份报告均按此表识别版本。中间诊断保留 [cycle1](../../outputs/deep_text_audit/cycle1.sha256)、[cycle2](../../outputs/deep_text_audit/cycle2.sha256)、[cycle3](../../outputs/deep_text_audit/cycle3.sha256)，用于解释先后结果。主回归之后只改了 nanochat/engine.py、scripts/chat_cli.py 和新增 tests/test_nucleus_sampling.py，另做 222 项覆盖相关路径的回归、CPU 全链和 RTX 新目录复跑。未把旧统计当成交付版整套重跑。

起始读取 AGENTS.md、docs/regression-audit-policy.md、README、训练及历史审计资料，第一轮风险和优先级见 [缺陷表](BUG_AUDIT.md)。递归检查 nanochat、scripts、tests、data、eval、runs、experiments、tasks、configs、docs、dev、dev-ignore 和 rsi。清单覆盖源码、测试、脚本、关键清单与配置，排除版本库、虚拟环境、生成缓存、历史运行产物和大语料原件。Parquet 按 [单独的视图清单](../../outputs/text_data/e1d3f66a9730ad12464e291aff70c630a05a48a6c52875170a24c9e91b00ef1d/manifest.json)绑定。审计报告和新的输出证据独立保存，避免清单自引用。全体清单内 653 个 Python 文件通过语法与顶层定义扫描，15 个 SH 通过 bash -n。逐条人工跟踪集中在实际训练、恢复、推理与评测路径，未声称所有函数分支都已执行。

WSL2 Linux 6.18.58.1、Python 3.12.3、PyTorch 2.9.1+cu128、CUDA 12.8、驱动 621.47、4060 Ti 16 GB、flash-attn 2.8.3、Triton 3.5.1、PyArrow 21.0.0、tiktoken 0.11.0、rustbpe 0.1.0、pytest 8.4.2。补测加载本机 FLA 0.6.2。独立 Qwen3 环境是本机 qvenv，Torch 2.11.0+cu126、transformers 4.57.6、PEFT 0.18.1、bitsandbytes 0.49.2、pytest 9.0.3，与原生引擎和 Qwen4 文本教师分别记录。

## 调用链和改动影响

[扫描索引](../../outputs/deep_text_audit/scan.json)包含 40 个变更或新增的源码与测试文件，以及每个 Python 文件的顶层定义。涉及的具体函数、行号、复现、测试和验收判据见 [BUG_AUDIT](BUG_AUDIT.md)。

- 实际单卡链从 [4060_full](../../runs/4060_full.sh)、[A800](runs/A800.sh)、[A100](runs/A100.sh) 进入 launch_text、training_cycle、stage_pipeline。RTX 覆盖 4060 系列、4090、5090。A100/A800 保持单进程、一张可见卡。4060.sh 仍是原有专用路线。H100_speedrun、独立 post_train、chat_rl、Qwen 适配和实验运行器各自保留，不套用新入口的资格结论。
- BASE、索引和 CPT 新增跨阶段学习率传递。BASE 保存补齐全局随机源。SFT 终评和早停状态分开。原生训练入口对无效调度、数值、采样和保存合同提前失败。新入口数据视图与身份绑定会改变新计划。旧训练目录不得覆盖或混作新实验。保留旧检查点读取路径，缺失的历史信息无法追补。
- Qwen4-35B-A3B 文本教师默认接入，训练集内 20 条验证过的回答、验证 6 条。教师原始提示、一致性和分区可校验，不自动加载本地大权重与学生抢占单卡。DPO 要提供真实偏好对。严格候选的选择与封存报告仍为独立步骤。
- 推理补充可选 Top-p，保护完整策略日志和原有默认行为。评测检查候选数量、权重 ID 和输出文件发布。未引入新模型架构或未经验证的性能替换。

## 九项判定

|问题|本轮结论|
|---|---|
|1 当前等级|L2，可用 BASE 工程，已有多阶段实训证据。|
|2 理由|CPU 全链从 BPE、随机初始化、进程中断恢复到 SFT、KD、RLVR、DPO、生成及评分，4060 Ti 上确认 BASE 实际写权重。小样本只验证机制。|
|3 距 L3|同一正式训练必须依次获准，具备真实独立偏好、奖励与安全验证，逐阶段续训、严格开发选择及封存评测证据。|
|4 是否有正式 BASE 阻断 Bug|修复了已复现的数值、恢复和空调度问题。当前受测路径未发现仍阻断 BASE 首步的确定性缺陷。正式 d32 单卡容量、未测内核、长程稳定性仍待验证。|
|5 是否可能无有效更新|可能。全零 LR、零监督和零奖励方差已有保护。BF16 存储小变化仍可能舍入消失，必须检查实际参数差。|
|6 学习率和策略有无依据|有显式公式与更新对照。d32 约 17.62 亿参数，343.60 亿输入槽，约 19.5 槽/总参数。现有语料按实验 tokenizer 约相当于 303 遍，未建立本地最优性。|
|7 精度静默风险|存在。半精度 CE、AdamW 极值现有门槛。主入口使用 BF16 计算、C 档词表及高精度关键归约，仍需防止低精度梯度和写回损失。|
|8 能否可靠保存与恢复|指定 CPU FP32 BASE 的四步逐步位级一致，SFT 与 CPT 有跨进程/中断测试。Gloo 故障受控。跨 GPU、NCCL、掉电、旧记录缺项的精确性未获证明。|
|9 能否完整训练和评估|小模型诊断链已闭环。正式两套中文评测 1/15、3/84，未晋级。没有取得可发布模型，也没有 GPT 或 Claude 同协议对照成绩。|

## 其余十四份报告

|领域|报告|
|---|---|
|缺陷与历史|[缺陷和回归](BUG_AUDIT.md) · [101 条历史风险与 13 条新增记录](HISTORICAL_BUG_REGRESSION.md)|
|数值实现|[模型数学](MODEL_MATH_AUDIT.md) · [优化器](OPTIMIZER_AUDIT.md) · [精度](PRECISION_AUDIT.md)|
|训练设计|[学习率](LEARNING_RATE_AUDIT.md) · [预算与缩放](TRAINING_STRATEGY_AUDIT.md) · [数据与分词](DATA_TOKENIZER_AUDIT.md)|
|全链可靠性|[检查点与续训](CHECKPOINT_RESUME_AUDIT.md) · [生命周期](TRAINING_LIFECYCLE_AUDIT.md) · [注意力与推理](ATTENTION_INFERENCE_AUDIT.md)|
|验收和发展|[公开技术对照](../规划/OPEN_SOURCE_COMPARISON.md) · [验收结果与命令](../../实验报告/综合验收/END_TO_END_ACCEPTANCE.md) · [实施顺序](../规划/IMPLEMENTATION_ROADMAP.md)|

自动化回归按完整用例名去重 **2076 通过，0 失败，1 跳过**。仅剩项目不支持的 FA3 FP16 组合。此统计与质量门槛拒绝分别记录。未经实测的技术或硬件不能视作通过。
