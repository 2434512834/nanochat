# 正式训练窗口增量开发

本轮仅写代码和模板，状态为 IMPLEMENTED_UNVERIFIED。没有执行 Python、测试、设备探测、数据处理、训练、推理、模型导出或量化。

## 基线和范围

修改前为 main cd653c842443d208b06b96d3e91307753fcd1327，与本地 origin/main 同一提交。保留工作区内已有的 training_ops、训练入口、中文任务、Agent 和分布式变更。项目声明 Python 3.10 及以上和 torch 2.9.1，待验收环境为 WSL Linux。

原有 launch_text 和 training_cycle 以完整课程为主。新入口只给显式窗口计划增加选段和时间分配，普通启动器、formal_cycle、mid_training、模型和词表默认值保持原样。既有的全面准入仍用于原启动器。窗口使用选段准入，复用本地 tokenizer、精确视图、质量检查、设备和容量检查、SplitGuard、恢复检查及开发集晋级。没有实测性能或训练效果依据。

## 入口和流程

以后使用 python -m scripts.formal_stages --config runs/a800_6h_formal.json --run。必须显式提供 --run。所有相对路径从仓库根目录解释。先复制模板并填写独立 run_dir、数据和预算。enabled 决定可选范围，按照注册顺序排列。--start 和 --end 包含两端，--skip 可重复，--only 单独运行一个已启用阶段。--device 支持 cpu、4060_ti、3090、a100、a800。每次独立选择使用新的输出目录。--resume 必须保持原配置、选段与身份，保留原始截止时间。--checkpoint 和 --rollback 二选一，均从既往晋级记录或对应 meta 文件在新窗口建立分支，原候选不会被删除或替换。接续训练需要同开发集、同严格策略及完整历史训练指纹的 V2 候选。模型初始化与原地恢复优化器属于两种不同操作。

### A100 和 A800 单卡 BASE

两张卡共用六小时模板。A100 使用独立的 run_dir 和 `--device a100`。新窗口在 DSA 和 SDPA 下默认请求 `--full-sequence-backend=torch`，保留 DSA 的长度和分数张量大小限制。可用 `--full-sequence-backend=standard` 对照分块路径。未传该选项时，模板中显式指定的后端优先，旧窗口按原计划恢复。

两卡默认微批均为 1。上下文 2048、全局批量 262144 tokens 时，`--base-microbatch 2` 将 BASE 梯度累积从 128 改为 64，SFT 保持模板值。覆盖值须整除全局批量对应的序列数。恢复时重复原启动参数，修改微批或后端需另开窗口。两卡的显存余量、吞吐和数值一致性均待独立实测。

| 阶段键 | 调用和数据 |
|---|---|
| register、audit、clean、classify | corpus_assets register、training_quality、clean_dialogues 和 catalog_specialists |
| dedup、quality、split、mixture | corpus_assets review、training_quality、corpus_assets base 和 training_ops freeze。split 按已声明的物理分区发布，mixture 自动绑定新 SFT 配方 |
| tokenizer、encode、pack | 仅装载本地快照。对冻结 SFT 配方调用原渲染器和 ConversationPacker 生成独立旁表，训练仍由原打包器执行 |
| base、cpt、mid、sft | training_cycle 直连 BASE、可选索引器与普通 SFT。CPT 走 stage_pipeline，MID 使用 mid_train 七阶段和原覆盖下限 |
| specialist_sft、agent_sft、distill | 复用 distill 的监督回答、Agent 动作和教师目标。Agent 默认启用原单设备记录，不能与原模块禁止的辅助目标混用 |
| preference、dpo、rlvr、agent_rlvr、align | 原 IPO 或 SimPO、DPO、RLVR、Agent 和 joint 入口。每项保留验证门槛，失败阻断 |
| evaluate、infer、candidate、export、quantize | 独立能力评测、chat_cli、候选选择、模型权重与分词器快照导出、原 MX-QAT 权重打包。量化要求已具备 MX-QAT，打包状态字典不用于精确续训 |

actions.<阶段>.args 使用固定本地模块和参数数组。{output} 是本次尝试的新路径，{tokenizer} 是快照目录，{dedup} 等引用之前完成的命令产物。清洗、分类和审核应各自绑定正确的来源，不能假定它们自动串成一套数据。native 下填写 V2 阶段的 steps、args、gates。operations 复用管理配置，另由 budget 统一注入跨阶段账本。candidate_selection 可设 best 或 promoted。训练内晋级检查始终保留，独立 evaluate 不参与晋级。

## 配置与边界

- d32_formal 的 cycle 指向真实 V2 架构来源，base_options 与 sft_options 映射原 CLI。上下文、批量、矩阵优化器、各组学习率、衰减、分段预热、保存与评测频率均在模板中列出。base_input_tokens 是原始全量计划，必须可整除全局批量。devices 指定精度、后端、微批和累积，实际显存由运行时读取。保留本地 Regex 13000。小设备模板不保证能装下同一模型。
- training_budget 以秒为单位。total_time_budget 是整个租约。data 包含准入，base 包含索引器、CPT 和 MID，sft 包含专项及蒸馏，dpo 含偏好，rlvr 含综合对齐，agent 单列。evaluation、checkpoint 和 shutdown_reserve 独立预留。update_margin 是人为设置的安全余量。measurements 按池提供实测 tokens_per_second、effective_tokens_per_second、steps_per_second、rollouts_per_second 和 evaluation_latency。未知值显示 UNKNOWN。max_steps、max_input_tokens、max_supervised_tokens、checkpoint_bytes 为 null 时不设置额外上限。磁盘和显存预留按字节计算。
- window.json 保存尝试历史、时间开销、活动阶段和剩余清单。每个尝试独立保存分配和结果，训练进度使用 progress.json。cycle 目录保存原计划、训练账本、检查点、晋级记录及评测。预算接入 Controls.reserve 和 complete，依靠原更新边界与原有模型、优化器、数据游标和 RNG 保存机制。租约耗尽不可通过重启重置。索引器没有中间步恢复。协作停机不能强制限制卡死进程、长算子或耗时过长的评估和保存。存储估算并非文件系统硬配额。
- 六小时仅为时间上限。不能据此判断全量 D32 能否训练完毕。模板仍需真实 tokenizer、BASE 视图、MID 实测预算、冻结 SFT 配方、各专项目录和独立评测摘要。新编排限独立单进程，不调整 FSDP 或 NCCL。

## 待验收

tests/test_formal_stages.py 包含选段、五设备模板、BASE 后端和批量覆盖、预算边界、缺失测量、失败恢复、配置与分配漂移用例。后续还要验证真实入口的父模型绑定、跨阶段泄漏、失败阻断、候选回滚、原子发布、低磁盘、预算临界停机、保存后续训、空监督、梯度和参数变化、固定 RNG、流和 KV 生命周期、吞吐和显存。旧入口及多卡回归独立安排。以上均未运行。
