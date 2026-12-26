# 中文 LLM 训练系统增量开发报告

本轮仅开发。代码交付状态为 IMPLEMENTED_UNVERIFIED。运行验收与正式训练准入为 BLOCKED。所有测试代码留待另行安排，本文没有本轮实测结果。

## 一、原有功能清单与修改前基线

- 本地 main 与本地跟踪的 origin/main 指向 cd653c842443d208b06b96d3e91307753fcd1327。未拉取远端。修改前已有已修改、已删除和未跟踪项，涉及中文任务、Agent、训练运营、SFT、阶段脚本、分布式、检查点和实验。保留这些工作，不清理历史目录。
- 按 AGENTS.md 先读回归规范、审计线索、优化候选与清洗报告，参考既有测试源码和打包入口。项目声明 Python 3.10+、Torch 2.9.1、PyArrow 21+。本次仅用 PowerShell 读源文件、报告与 Git 基线，用补丁写文件。未探测实际 WSL、Python、GPU 或依赖版本。
- 现有 LCCC 清洗、分类、分区、清单、哈希、离线审计、FairSampler、local-sft-v1、ConversationPacker、区域损失、正文与结束符准确率、异常突增、Top-K KD、Agent 模拟器及训练视图、持续学习、晋级门槛、训练账本、RunRecorder 和 SQLite 实验索引均作为增量开发基础。
- 用户列举的三类对话训练数据共 6,443,340 条。既有清洗报告另计英文及待定 4 条。604 条专项训练记录含 32 条索引，不能把它们当成新增问答。数字来自既有材料，未重扫。

## 二、发现的功能缺口与修改前风险

已知缺口包括 inventory 无法单独说明派生关系与完整身份，现有精确去重不能覆盖改写，有限配方缺少来源和任务预算联动，整体 EOS 指标不能反映答案质量，完整周期缺少灵活窗口。对话占比造成专项不足是风险假设，尚无本轮学习曲线或能力证据。

修改前计划沿着数据来源、分区、渲染、全局抽样、按 rank 装包、标签、评测、检查点、候选和报告追踪。拟变更范围见第六、七节。P0 风险为标签泄漏、错绑环境、越过训练预算、误恢复或误晋级，P1 风险为过量重复、难例挤出基础题、失真分母、开销和发布竞态。对应的后续验收计划见第十四节。保留已有训练模型、默认配方、特殊词元、注意力及优化器实现。

## 三、本次新增功能

| 模块 | 本次开发 | 状态 |
|---|---|---|
| 数据资产与中文 BASE | 资产与派生视图、inventory、离线文档、段落分块、文档边界、质量旁表、重复候选、分组及审核、三分区 BASE 导出 | IMPLEMENTED_UNVERIFIED |
| 多任务配比 | 预算、分母、难度、质量、阶段、温度、计划与实际曝光统计、批准的补充数据源 | IMPLEMENTED_UNVERIFIED |
| 中文专项 | 13 个任务族、组合操作、数学与逻辑参考、基于材料的反事实、语言控制、代码文本、SFT 和可验证任务投影 | IMPLEMENTED_UNVERIFIED |
| Agent | 正向示范绑定隐藏场景与轨迹、重新使用模拟器重放、保留错误历史并屏蔽其监督，原有偏好及 RL 路线继续使用 | IMPLEMENTED_UNVERIFIED |
| 监督与学习有效性 | 可选分任务教师强制统计、自由生成结果分组、阶段时序、退化和记忆风险提示 | IMPLEMENTED_UNVERIFIED |
| 课程与保护 | 窗口级控制、历史训练回放配比、基础保留、按独立开发集晋退、候选保留 | IMPLEMENTED_UNVERIFIED |
| 正式训练 | 28 个阶段登记、V2 选段与恢复、预算、D32 参数来源及设备模板 | IMPLEMENTED_UNVERIFIED |
| 实验与异常 | 实验字段投影、多格式导出、异常分类与恢复候选接口 | IMPLEMENTED_UNVERIFIED |
| 能力评测 | 独立本地检查点或已记录输出、分项评分、环境终态、跨阶段对比 | IMPLEMENTED_UNVERIFIED |

## 四、本次修改功能

- local_recipe 增加显式 allocation 分支。原配方保持旧采样算法。新配方全局排序后再由原有 rank 步幅划分，按完整文档预留输入，实际提交按移位后的装包位置结算。未启用课程时不改难度策略。
- chat_sft 的 Agent 渲染和冻结阶段共享掩码。观察、用户、工具目录不参与目标监督，已标错动作仍可见。检查点保留实际提交分布和可选 next_curriculum，当前轮恢复继续按原冻结索引和 packer 状态进行。
- eval.loss_eval 仅在新开关开启时汇集每个文档的标量结果，复用既有 logits 和跨 rank 汇集。记录正文、EOS、有效及被屏蔽目标、工具动作、参数、答案、首尾命中、长度、截断和整段精确命中。工具参数是动作的子集。普通回答缺独立答案区间时取最后一轮可监督正文。Agent finish 以整条正向 JSON 正文为口径。整段命中要求所有受监督位置正确且未截断。参考答案为空与模型自由生成空答单独记录。
- 训练周期按配置追加能力保护。原晋级条件仍然有效。训练记录添加本地源码摘要、变动分类、参数量、学习率、逐步速度、峰值和失败原因等可取得字段。未知值留空。

## 五、已有功能复用情况

沿用 strict JSON 读取、原数据读取和清洗规则、SQLite 近重复索引及 BASE 转换器。复用原中文任务、Conditional Embedding、Agent 会话和动作标注、原生蒸馏/DPO/RLVR、FairSampler 排列、原打包器及优化器。沿用 training_cycle、训练资源账本、原候选与恢复机制、评测器、异常引用及 OOM 建议。没有建立第二套训练循环，没有增加依赖在线服务的默认路径。

## 六、实际新增文件

以下按本次编写范围列出，含本文，不把基线中的其他未跟踪文件列为本次新增。

- nanochat/corpus/{__init__,registry,documents,scoring,review}.py
- data/zh_skills/specialists/{__init__,text,math,logic,grounded,code}.py
- nanochat/training_ops/{allocation,recipe_sources,curriculum,learning,registry_export,incidents,formal_window,formal_recipe,window_budget}.py
- eval/{task_supervision,capability_evaluation}.py
- scripts/{corpus_assets,zh_specialists,learning_review,capability_evaluation,formal_stages}.py
- runs/{corpus_registry,corpus_quality,base_corpus,specialist_mixture,sft_mixture,agent_mixture,agent_curriculum,learning_policy,incident_policy,training_budget,a800_6h_formal,d32_formal,capability_evaluation}.json
- tests/{test_corpus_assets,test_zh_specialists,test_training_incremental,test_capability_evaluation,test_training_incidents,test_formal_stages}.py
- docs/{corpus_assets,zh_specialists,training_incidents,formal_stages,llm_training_incremental_development}.md

## 七、实际修改文件

- nanochat/local_recipe.py、nanochat/run_identity.py
- nanochat/training_ops/{mixture,admission,experiments,runtime}.py
- scripts/{training_ops,training_cli,base_train,chat_sft,training_cycle}.py
- eval/loss_eval.py

这些文件中部分原本就有未提交内容，仅在相关入口做增量接入。未提交、推送、重置或覆盖远程分支。

## 八、新增配置参数

| 配置 | 含义及默认边界 |
|---|---|
| corpus_registry、corpus_quality、base_corpus | inventory、sources、views、分区、来源、SHA、质量规则、分桶、召回、文档字段及窗口。清单无根目录时不连接云端。规则无法判断的语义项记 UNKNOWN。[数据说明](../数据与中文能力/corpus_assets.md) |
| specialist_mixture | seed、language、length_range、splits、tasks、可选 code_source。sample_count 按每任务完整组计。数学视图、逻辑及风格控制合并在 tasks，避免重复配置。[专项说明](../数据与中文能力/zh_specialists.md) |
| sft_mixture、agent_mixture | field 选 source_id、task、domain、difficulty、quality_bucket 或 training_stage。weight_unit 选 samples、inputs、supervised。weights 是相对比例。allocation.temperature 默认为 1，min_ratio/max_ratio 为实际硬边界，max_weight_error 为目标偏差。max_repeats 为首轮之外的次数，caps 同时限制样本、内容和簇。global_budget、task_budgets、source_budgets 分别限制 samples、inputs、supervised。min_task_supervised 是硬下限。 |
| shortfall、supplements | 默认 stop。reduce 在耗尽处缩短全局计划，redistribute 在剩余池间继续，发生不足保留 INSUFFICIENT_DATA。正权重零监督、低于硬下限仍拒绝。supplements 只允许已声明 SYNTHETIC 来源，先用主池。显式生成选项仅调用仓内专项生成器，重放不重新生成。 |
| review、review_sha256、dataset_id | 可选 JSONL 或 Agent 训练来源审核目录、清单 SHA 与资产 ID，按原文件、文件 SHA 和位置连接决策。只接收 keep 且 A/B/C。dev 保持原分区。 |
| learning_policy | diagnostics 的 gap、min_change、dominant_share、min_inputs 是报告阈值。curriculum 支持 fixed、steps、tokens、dev，配置 initial_level、thresholds、basic_level、basic_ratio、hard_ratio、protected_tasks。dev 晋退需 protocol、promote、retreat。stages 中的保护默认关闭，启用后按任务 max_regression、min_improvement、promotion_rule 和 rollback_rule 决策。 |
| agent_curriculum | 原生 Agent 分阶段 levels、basic_replay、hard_replay。示例的最后阶段从第 500 步开始，需匹配实际步数。 |
| training_budget、a800_6h_formal、d32_formal | 时间分配、保存与评估预留、工作量上限、阶段选择、恢复、参数来源和设备配置。仅显式启动。没有测量值的预测为 UNKNOWN。[正式训练说明](../训练方法/formal_stages.md) |
| incident_policy | recovery.incidents 选择分类策略、连续阈值及安全处置，默认不跳过。参见[异常说明](../运行与评测/training_incidents.md)。 |
| capability_evaluation | tasks、stages 是允许列表，generation 指定本地解码预算、种子和温度。没有自动执行。 |

## 九、新增 CLI 入口

以下是未来 WSL 使用的模块名与参数索引，本轮均未调用。

- scripts.corpus_assets 提供 register、review、documents、base。base 可显式传 --curriculum，按训练文档保留基础比例，留出分区不参与筛选。
- scripts.zh_specialists 接收 --config 和 --output。scripts.training_ops freeze 沿用原 --tokenizer-dir 和 --max-seq-len，增加可选 --prepare-supplement SOURCE_ID ZH_CONFIG，使用新目录。coverage 可读 --checkpoint 获取实际曝光。
- scripts.chat_sft 增加 --sft-task-diagnostics 以及 --sft-short-answer-tokens，默认关闭诊断，短答上限默认 16。原 --sft-content-accuracy 独立保留。
- scripts.learning_review 提供 diagnose、guard、advance、replay、agent、rollouts。共用 --policy、--input、--output，按需传 --stage。
- scripts.formal_stages 显式 --config 与 --run，支持 --start、--end、--skip、--only、--checkpoint、--rollback、--resume、--device。
- scripts.training_ops export 读取现有索引，--export 文件扩展名选择 .json、.jsonl、.csv 或 .md。list 和 compare 原入口保留。
- scripts.capability_evaluation 需要 --cases、--cases-sha256、--stage、--output，选择 --predictions 或 --checkpoint-dir 加 --step。可用 --compare-with，默认 CPU。

## 十、不同模块的调用关系

1. Registry 和 review 生成旁表。BASE 导出交给原 Parquet 转换和读取链，CPT 可用 text 文档。JSONL 训练旁表由 recipe_sources 连接。
2. 专项投影或独立 Agent 视图进入 local_recipe.build，再经 allocation、mixture.audit、源文件双向绑定进入冻结计划。SFT replay 复建计划并比较身份。评测诊断、提交曝光和下一窗口状态分别进入现有元数据。
3. 学习记录的 history 按 before、during、after 顺序传入。每项含 step、checkpoint_id，可附 sft_metrics、supervised_tokens 任务计数和相对路径 reports。按同一任务、切片、量表、数据及协议比较。提示损失下降但回答未改善、仅 EOS 改善、训练与开发分离、改写或模板依赖、固定回答、频次偏差、缺失监督。诊断结果不能直接控制晋级。
4. 独立评测 JSONL 每题含 id、task、split、slice、rubric。普通题给以 user 结束的 messages，参考 answer 单独保存。exact、numeric 加 atol、set、json、fields、program 加 verifier 分开评分。environment 给公开 question 和独立 v2 environment，复用 public_prompt 与 Session。human 与 local_judge 给 criteria，缺评分为待评。人工结果可随预测提供 rating，本地裁判用 evaluate 的 judge 回调。程序评分只允许登记的非执行规则。
5. 预测记录为含套件 suite_sha256、stage、checkpoint_id、predictions 的 JSON 对象，按题号存 text、finish_reason、可选 tokens 或动作字符串数组 actions。记录回放与直接模型评测分开。结果保存哈希与分组统计，不混合不同量表。支持 standard、unseen_template、unseen_entity、unseen_range、composition、paraphrase、retention、unseen_tool、counterfactual。

## 十一、与现有训练流水线的接入情况

- SFT 将冻结文件交给 --sft-sampling-recipe 或启动器 --sft-local-recipe。新配置是可选示例，未替换原配方。新来源需独立 train/dev。Agent path 指向包含 agent、sft 或 kd 子目录的根目录，view 指定正向示范。DPO 和 RLVR 保持各自原生数据链。
- allocation.curriculum 接收 config 和可选 state。当前冻结轮内难度固定，保存的 next_curriculum 按已提交更新数和全局有效目标推进，用于下一窗口。advance 接收累计 steps、tokens、可选 state、observation、hard。hard 仅允许训练样本身份。BASE 窗口不支持 hard_ratio 或 protected_tasks，需按入口配置。agent 可输出既有课程格式。rollouts 接收 rows、seed、budget，输出完整组索引，仍由调用方交给原采样器。
- replay 将 current 与 history 的训练来源权重转换为 source_id 配比。训练周期的 training_ops.regression_guard 接收 learning_policy.stages 形式的映射。以前一晋级模型的同协议 dev 分域结果为基准，首个受保护阶段前要有快照。stop 或 previous 可阻断，保留原晋级指针及候选。实际回到历史模型使用显式窗口回滚。
- 正式窗口沿用 V2 和既有训练入口。阶段登记不保证任意组合具备合法上游。选段仅限已启用步骤。预处理按声明分区，编码和打包可形成 SFT 旁表。中断采用协作式安全边界。
- 实验输出的 working_tree_digest 为白名单源码内容摘要，working_tree_changes 为 Git 状态分类数量。dataset_sha256 可为数据身份清单的摘要。累计吞吐量按有完整计时的更新计算，空缺不填虚构数据。峰值为已有 CUDA 峰值统计口径。

## 十二、与其他 CODEX 开发任务的依赖

依赖工作区现有 Agent v2、中文任务、工具环境、训练运营、分布式和检查点开发。没有覆盖 Agent 核心、重写 FSDP/NCCL、修改 Attention 算法或重新训练分词器。工作区并行变动未进行兼容性验收。

## 十三、后续需要准备的数据

需准备有授权与明确归属的通用中文文档、物理隔离的 train/dev/validation/test、实际资产散列、已审训练数据、足量专项组、正向工具轨迹及其环境、独立开发和泛化题、配套评分规则、分词器快照、真实 D32 参数来源与阶段预算。示例路径、权重和阈值均待按真实数据确定。没有读入云端分片或生成正式语料。

## 十四、后续需要执行的验证

| 历史风险 | 相关性与后续验收 | 本轮结果 |
|---|---|---|
| CUDA 异步与生命周期 | 评测张量、预取、跨流和停点 | 未验证 |
| 浮点稳定 | 极端权重、非有限值、分母、FP32 参考及混合精度 | 未验证 |
| 训练正确性 | 空监督、跨微批全局归一化、梯度、范数、优化器、学习率和参数变化 | 未验证 |
| 采样与上下文 | 超长、截断、EOS、自由生成和工具预算 | 未验证 |
| KV 与注意力 | 无算法改动，仍需原引擎预填和增量推理回归 | 未验证 |
| 检查点和完整性 | 指纹漂移、并发发布、写入中断、旧版本、4 步与 2+2 步恢复、RNG 和游标 | 未验证 |
| 数据与分词器 | 严格 JSON、Unicode、分区、近重复、工具掩码、组身份与实际数据入口 | 未验证 |
| 分布式 | rank 切分、空分片、奖励分组、归约、全局预算、NCCL 与 FSDP | 未验证 |
| 性能与质量 | 同条件开关 A/B，吞吐、有效目标每秒、时间、显存、磁盘及大规模召回成本 | 未验证 |

后续在 WSL Linux 分别安排新增测试、原有历史回归、真实入口和故障注入，另行安排 GPU 与多卡。本轮验证命令为零，未启动测试收集，无通过、失败或跳过统计。未测训练数值、学习效果、恢复结果或性能变化。无设备检测数据。

## 十五、尚未完成的功能及原因

| 项目 | 状态 | 边界 |
|---|---|---|
| 语义质量与泄漏 | PARTIAL | 规则与本地回调不能证明语义正确或零泄漏，召回和阈值需真实数据校准。 |
| 专项泛化 | PARTIAL | 外层模板分离，内部句型与算式可共享。数字范围约束基础操作数，组数不保证覆盖每个子项。 |
| 全阶段动态课程与恢复 | PARTIAL | 提供窗口和分组接口。尚未对每个在线训练循环自动换难度、重试或改批。连续异常处理需调用方显式接入。 |
| 正式训练 | PARTIAL | 单进程编排，父模型需同协议完整 V2 候选，索引器无中间步恢复，量化限项目已有路径。协作式停机无法承诺强制时限。D32 全量工作量与六小时窗口的关系未知。 |
| 独立评测数据与人工评分 | PARTIAL | 本轮只写代码和配置，未制作题库，未接入具体本地裁判模型。 |
| 实测与发布准入 | BLOCKED | 用户明确要求暂不验证。未训练、推理、测试、生成、清洗、下载、连接云端、提交或推送。 |

本轮开发到此停止。后续验证需单独安排。
