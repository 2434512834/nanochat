# 项目对照表

以下分类是针对候选技术的处置，不能当作整体排名或验证成绩。详见 [技术表](TECHNIQUE_DATABASE.md) 和各项目的来源边界。

|项目|处置|代码或配置范围|研究结论与下一步|
|---|---|---|---|
|[001 nanoGPT](projects/001.md)|E|实现或配置定位|随机 memmap 切片，按微批数除损失并在反缩放后裁剪；存档缺下一批随机抽样所需完整状态。保留本地游标与按有效目标计权。|
|[002 nanochat](projects/002.md)|A|实现或配置定位|BASE 读回数据加载器状态，分矩阵和词表参数计算更新，验证用 BPB。保留按字节对照并另查恢复边界，不能直接采用上游超参。|
|[003 llm.c](projects/003.md)|F|实现或配置定位|CUDA 训练把舍入随机数和上一次更新前的随机状态分开存放。低精度写回可做随机舍入实验，须重放相同舍入序列。|
|[004 MiniMind](projects/004.md)|F|实现或配置定位|主损失加辅助损失后除固定累积次数，末尾不足一组也触发更新。借来做尾批反例，不能套用到变长监督。|
|[005 Steel-LLM](projects/005.md)|F|实现或配置定位|Fabric 将优化步换算成微步，分别控制只载入模型与连数据一起恢复。补查中文多源数据变更后的游标有效性。|
|[006 GPT-NeoX](projects/006.md)|D|实现或配置定位|train.py 调入 megatron/training.py，梯度累积循环与 DeepSpeed 相连。只借用溢出时跳步的回归思路。|
|[007 Megatron-LM](projects/007.md)|D|实现或配置定位|pretrain_gpt 把 loss_mask、位置和打包信息传给 forward_step。单卡保留显式文档隔离，用它核对跨文档损失。|
|[008 TorchTitan](projects/008.md)|F|实现或配置定位|train.py 解析配置并交给 Trainer，入口层负责失败报告。单独核验配置快照及实际 Trainer 后再评估并行切分。|
|[009 OLMo / OLMo-core](projects/009.md)|F|实现或配置定位|示例按实验配置组建 trainer，状态含全局步和数据进度。评估回调异常时能否保存完整训练事务。|
|[010 nanotron](projects/010.md)|C|实现或配置定位|run_train 按阶段与数据目录传递已消耗样本和 token。建议为 MID 跨阶段重用同一语料增加逐来源累计消费账本。|
|[011 Cerebras-GPT](projects/011.md)|D|实现或配置定位|Cerebras modelzoo 的 GPT2ModelConfig 与 Trainer 分工清晰，属于框架旁证。CS 系列硬件路径不进入 CUDA 单卡。|
|[012 BLOOM](projects/012.md)|D|实现或配置定位|BigScience 的 Megatron 分支把流水线取批、损失与前向拆开。保留对齐掩码的测试，不采用流水线并行。|
|[013 Pythia](projects/013.md)|F|实现或配置定位|Pythia 发布库含分片校验工具。训练主体需查 GPT-NeoX 与具体配置。建议用检查点序列研究中文能力拐点。|
|[014 OpenLM](projects/014.md)|F|实现或配置定位|main 负责分块读数和检查点，train_one_epoch 管理反传。比较跨文件恢复时有无少读或重复计数。|
|[015 LLM Foundry](projects/015.md)|F|实现或配置定位|train_from_yaml 进入配置校验与训练。对照本地计划，优先复查配置覆盖后的最终值。|
|[016 DeepSpeed](projects/016.md)|D|实现或配置定位|DeepSpeedEngine 包装 backward 与 step。单卡无 ZeRO 分片收益证据，保留显式优化器审计。|
|[017 Transformers + Trainer](projects/017.md)|A|实现或配置定位|Trainer 管理训练步、回调、优化器与恢复。作为通用参照，已有入口保持独立数据身份和门禁。|
|[018 TRL](projects/018.md)|F|实现或配置定位|DPOTrainer 把偏好整理与损失分开。对照同一提示的截断、参考分数和 response mask 再换实现。|
|[019 LLaMA-Factory](projects/019.md)|A|实现或配置定位|run_exp 按任务派发工作流。与本地按阶段生成子命令相近，复用本地路由避免第二套配置。|
|[020 Axolotl](projects/020.md)|F|实现或配置定位|train 在创建模型前单独设置初始化种子。给恢复测试加参数初始化与数据随机流隔离检查。|
|[021 LitGPT](projects/021.md)|A|实现或配置定位|pretrain 分离 get_lr、数据加载、初始化与保存。优先对照末步学习率和累积边界。|
|[022 T5](projects/022.md)|D|实现或配置定位|Mesh TensorFlow 入口接收任务与混合配置。编码器解码器目标不直接替换中文因果训练。|
|[023 mT5](projects/023.md)|F|实现或配置定位|multilingual_t5/tasks.py 注册跨语言任务和混合。训练循环依赖 T5 家族，适合补独立多语言评测。|
|[024 BERT](projects/024.md)|D|实现或配置定位|预训练脚本同时计算遮盖词和句间目标。只迁移掩码索引及填充测试，不迁入双向注意力。|
|[025 UL2](projects/025.md)|F|关联来源|UL2 目录公开检查点和配置链接。T5X 可执行通用训练，未见此处给出完整原始多目标采样流水线。|
|[026 OPT / metaseq](projects/026.md)|D|实现或配置定位|metaseq 的 cli_main 串联训练、验证与统计同步。已归档框架只作大批次恢复参照。|
|[027 Llama Recipes](projects/027.md)|F|实现或配置定位|llama_cookbook 的 main 提供微调流程。模型发布和原始预训练仍须分开，优先对比 LoRA 数据遮罩。|
|[028 MobileLLM](projects/028.md)|F|实现或配置定位|pretrain 由 JSONLIterator 和可迭代加载器供数。评估小模型减少头数或共享权重时需把输出层也计入。|
|[029 GPT-Neo](projects/029.md)|D|实现或配置定位|main.py 是旧的分布式训练入口。只保留数据切分和稀疏模式的历史对照。|
|[030 GPT-J-6B](projects/030.md)|D|实现或配置定位|mesh-transformer-jax 由 train.py 管理设备与状态；JAX 切分不作为 PyTorch 单卡必选依赖。|
|[031 The Pile / Pythia Training Stack](projects/031.md)|F|实现或配置定位|the_pile/pile.py 含语种统计、组分采样与去重输入生成。与 Pythia 的模型训练分开核算。|
|[032 SantaCoder](projects/032.md)|D|实现或配置定位|BigCode Megatron 分支按 forward_step 和 loss_func 训练。缺具体 SantaCoder 配方对应证明，不能认定为完整复现。|
|[033 StarCoder / StarCoder2](projects/033.md)|F|实现或配置定位|StarCoder2 发布仓核到微调 main，分布式预训练另查 BigCode。可研究按代码语言划分验证集。|
|[034 CodeGen](projects/034.md)|F|实现或配置定位|CodeGen1 提供 DeepSpeed 入口，不能据此推断 2 和 2.5 共用训练过程。只对照代码数据边界。|
|[035 CodeT5 / CodeT5+](projects/035.md)|D|实现或配置定位|run_gen 交替执行 PPL 和生成评测。适合借鉴分开评估，编码器解码器不迁入。|
|[036 MPT](projects/036.md)|F|实现或配置定位|LLM Foundry 的 MPT 实现单独构造 targets 并计算 logits 损失。核对标签移位，不能当作原始 MPT 数据配方。|
|[037 RedPajama-INCITE](projects/037.md)|F|实现或配置定位|RedPajama-Data 的 MinHash 位于数据处理包。可先量化中文短句误杀，暂不取代精确去重。|
|[038 OpenLLaMA](projects/038.md)|F|关联来源|发布目录主要给文档，训练指向 EasyLM。追踪 LLaMA 训练脚本与转换后的分词器兼容性。|
|[039 TinyLlama](projects/039.md)|A|实现或配置定位|TinyLlama 脚本含 train、validate 和独立学习率函数。与 Steel 衍生版对照采样顺序，保持本地调度。|
|[040 SmolLM / SmolLM2](projects/040.md)|F|实现或配置定位|text/pretraining 提供分尺寸配方，微调另有 train.py。基座依赖 nanotron，适合研究分阶段混合比例。|
|[041 OLMo 2](projects/041.md)|F|实现或配置定位|scripts/train.py 进入 olmo/train.py 的 Trainer。可核验交叉熵、LR 监控和恢复，需另绑 OLMo2 发布配置。|
|[042 DCLM](projects/042.md)|F|实现或配置定位|DCLM 用独立路径识别重复行并写回过滤结果。纳入可恢复精确去重对照，不把重复提示视为重复对话。|
|[043 InternEvo](projects/043.md)|D|实现或配置定位|InternEvo 的训练主函数面向并行环境。保留配置映射，不引入并行运行依赖。|
|[044 InternLM / InternLM2](projects/044.md)|F|关联来源|发布目录将微调文档和训练框架分开，训练循环另查 InternEvo。版本与原始语料仍待逐一匹配。|
|[045 CPM-Bee](projects/045.md)|D|实现或配置定位|CPM-Bee 预训练中相对位置分桶与混合数据结构耦合。与本地 RoPE 不同，先测位置边界。|
|[046 CPM-Ant](projects/046.md)|F|实现或配置定位|旧链接失效，CPM-Bee 同仓保留 ant 预训练数据类。仅证明数据组件存在，须核实完整启动入口。|
|[047 ChatGLM3](projects/047.md)|F|实现或配置定位|finetune_hf 负责加载模型与评测并支持对话微调。对比轮次模板和监督位置，不当作基座预训练。|
|[048 FlagAI](projects/048.md)|F|实现或配置定位|Trainer 聚合训练与保存最佳权重。优先比对验证选择和最终发布是否混用同一数据。|
|[049 ms-swift](projects/049.md)|F|实现或配置定位|cli/sft 接入 SwiftSft，属于通用后训练。优先对照教师文本格式和最大长度截断。|
|[050 RWKV-LM](projects/050.md)|D|实现或配置定位|RWKV-v5 有版本专用训练脚本，时间混合状态改变恢复与推理接口，独立试验。|
|[051 Mamba](projects/051.md)|D|实现或配置定位|Mamba 模块的状态更新和选择性扫描改变缓存布局。保留 Dense 对照，不能只测短序列速度。|
|[052 TorchScale / RetNet](projects/052.md)|D|实现或配置定位|RetNetDecoder 显式构造相对位置和递归状态。需同时验证并行训练与逐 token 输出。|
|[053 xLSTM](projects/053.md)|D|实现或配置定位|xLSTMBlockStack 组合不同循环块，不能复用现有 KV 断言。列入独立架构实验。|
|[054 NeMo Framework](projects/054.md)|D|实现或配置定位|原 NeMo 地址已指向 Speech，历史 v2.4.0 的 LLM API 提供训练封装。新训练能力另查 Bridge 和 AutoModel。|
|[055 Megatron-Bridge](projects/055.md)|D|实现或配置定位|Megatron Bridge 提供 pretrain 框架入口，依赖模型提供器和并行配置。仅借鉴配方分层。|
|[056 BGE / BGE-M3](projects/056.md)|F|实现或配置定位|AbsEmbedderTrainer 基于通用训练器封装嵌入学习。适合检索评测，需先审核负样本分布。|
|[057 E5 / multilingual-E5](projects/057.md)|F|实现或配置定位|unilm/e5 提供 BEIR 和 MTEB 评测脚本；不能由 RetrievalModel 推断预训练采样器。先对齐检索指标。|
|[058 GTE](projects/058.md)|F|资料核对|GTE 先按官方模型卡定位，GitHub 同名候选返回 404。仅评估检索增强用途，不宣称复现训练。|
|[059 Jina Embeddings v2 / v3](projects/059.md)|F|资料核对|Jina v2 与 v3 需分开核查池化和任务适配器。同名 GitHub 候选失效，不能当完整训练代码。|
|[060 ColBERT / ColBERTv2](projects/060.md)|F|实现或配置定位|ColBERT 的 train 分离编码器冻结与更新。多向量索引成本另算，不能复用生成 BPB 判断效果。|
|[061 MiniCPM5](projects/061.md)|F|实现或配置定位|MiniCPM 家族提供 SupervisedDataset 和微调入口。MiniCPM5 具体基座配方仍须核实，先测小模型指令模板。|
|[062 MiniCPM4 / MiniCPM4.1](projects/062.md)|F|关联来源|同仓微调工具可参照，4 与 4.1 的预训练和长上下文证据分版本核实，勿套用最新默认值。|
|[063 SteptronOss](projects/063.md)|D|实现或配置定位|SFTExp 关联数据配置和训练实验，集群调度不作单卡依赖。可对照实验配置归档。|
|[064 Qwen3-Embedding / Qwen3-Reranker](projects/064.md)|F|实现或配置定位|Qwen3-Embedding 的 TransformersTextEmbedder 用于编码评测。重排器和生成模型应独立评测。|
|[065 TRL / Open-R1](projects/065.md)|F|实现或配置定位|Open-R1 的 GRPO 入口拉起对应训练器。维护转向 TRL，保留可验证奖励的诊断思路。|
|[066 Sentence Transformers](projects/066.md)|F|实现或配置定位|BaseTrainer 抽象句向量训练。优先用留出检索任务验证近重复召回，避免向训练集泄漏检索答案。|
|[067 M3E](projects/067.md)|F|关联来源|M3E 核对 uniem 实际脚本和 Finetuner。检索向量不能直接充当因果语言模型训练目标。|
|[068 BCE Embedding / BCE Reranker](projects/068.md)|F|实现或配置定位|BCEmbedding 提供 EmbeddingModel 编码。可做离线语义近邻复核，不能仅据相似度删除训练数据。|
|[069 Conan-Embedding](projects/069.md)|F|资料核对|厂商字段有误，核对 TencentBAC 的 Conan。暂按模型卡证据，等确认训练数据与负例构造。|
|[070 NV-Embed](projects/070.md)|F|资料核对|NV-Embed 的模型卡可核查表示学习任务。先厘清授权及训练实现，再考虑离线数据辅助。|
|[071 Arctic-Embed](projects/071.md)|F|实现或配置定位|Arctic-Embed 的 mteb_retrieval 执行检索评估。低位压缩样例不代表训练状态能安全降精度。|
|[072 BGE-en-icl / BGE-Multilingual-Gemma2](projects/072.md)|F|关联来源|与 BGE 共用训练器参照，ICL 版本和 Gemma2 底座需分开核验提示前缀及长文本截断。|
|[073 Jina-ColBERT-v2](projects/073.md)|F|实现或配置定位|Jina 的 ColBERT 派生库保留 train 和冻结路径。版本权重的真实采样配方仍待核实。|
|[074 PEFT](projects/074.md)|F|实现或配置定位|LoRA layer 在原层旁实现低秩更新。适合独立 SFT 试验，须查冻结层、合并误差和恢复映射。|
|[075 Accelerate](projects/075.md)|A|实现或配置定位|Accelerator 统一混合精度与累积上下文。单卡已有对应路径，先验证有效批量，避免双重缩放。|
|[076 DeepSpeed-Chat](projects/076.md)|D|实现或配置定位|DeepSpeed-Chat 第三阶段构建提示数据并执行 RLHF。多模型同时驻留显存代价高，先用离线偏好。|
|[077 OpenRLHF](projects/077.md)|D|实现或配置定位|OpenRLHF 的 PPO Ray 入口组织多角色。云端分离式 rollout 可研究，单卡默认不启动集群。|
|[078 verl](projects/078.md)|F|实现或配置定位|verl 分离 PPO 任务运行器与优势和损失计算。可对照奖励标准化与全等组，须测试旧策略来源。|
|[079 LLMs-from-scratch](projects/079.md)|A|实现或配置定位|train_model_simple 保持教学链路简短。作为最小前反向参照，本地保留游标、掩码与门禁。|
|[080 Marin](projects/080.md)|F|实现或配置定位|Marin 的 fuzzy_minhash 构造候选属性。此次只引入独立精确过滤，未将近似相似直接判重。|
|[081 Tülu 3](projects/081.md)|F|实现或配置定位|Tülu 对应 Open-Instruct，DPO 脚本含参考分数缓存。若引入需绑定策略、分词器和截断策略。|
|[082 torchtune](projects/082.md)|A|实现或配置定位|单设备全参数微调配方组织训练与恢复，适合对照本地 SFT 的优化步边界。|
|[083 MLX-LM](projects/083.md)|D|实现或配置定位|MLX-LM 的 iterate_batches、evaluate、train 分层可读。Apple 后端不替换现有 CUDA 路径。|
|[084 ColossalAI](projects/084.md)|D|实现或配置定位|Booster 将并行策略注入模型和优化器。当前单卡无需加载集群插件，跨卡方案另列。|
|[085 OpenAssistant](projects/085.md)|F|实现或配置定位|SFT 入口单独检查 tokenizer。引入角色前缀和保留符号反例，避免助手之外的区域被监督。|
|[086 OpenEuroLLM](projects/086.md)|D|实现或配置定位|LUMI 分支的 Bridge 预训练适合作多语种集群参照。不能将通用入口视作所有欧盟模型的实际配方。|
|[087 Apertus](projects/087.md)|D|实现或配置定位|已核实 Apertus 1.5 8B 第一阶段启动文件。与一代从零预训练分开，先研究阶段降温。|
|[088 prime-rl](projects/088.md)|D|实现或配置定位|prime-rl 区分训练端与 rollout，前反向结果独立建模。多进程异步队列需额外审计策略陈旧度。|
|[089 SkyRL](projects/089.md)|D|实现或配置定位|SkyRL 的 RayPPOTrainer 创建模型组。可借鉴训练和推理权重同步断言，暂不启用分布式。|
|[090 NeMo-RL](projects/090.md)|D|实现或配置定位|NeMo-RL 的 run_grpo 是算法入口。研究全零方差组过滤，集群调度不进入本地依赖。|
|[091 Alignment Handbook](projects/091.md)|F|实现或配置定位|对齐手册的 sft 入口由参数和训练器组装。对比模板与评测分区，配方版本需固定。|
|[092 Stanford Alpaca](projects/092.md)|A|实现或配置定位|Alpaca 显式组织提示与监督区间并有独立 collator。保留本地多轮回复监督和边界测试。|
|[093 Open-Instruct](projects/093.md)|F|实现或配置定位|Open-Instruct 的 finetune 负责整合配置。不要与 81 的偏好缓存路径混用，先比较数据打包。|
|[094 Happy-LLM](projects/094.md)|F|实现或配置定位|教学工程提供 DDP 预训练与工具训练示例。使用前者核对累积，后者仅作工具奖励边界资料。|
|[095 PaddleNLP](projects/095.md)|D|实现或配置定位|PaddleNLP 的 Trainer 使用 Paddle 状态管理。对照恢复契约，不引入另一套张量运行时。|
|[096 Lingua](projects/096.md)|F|实现或配置定位|Lingua 把 lr_wsd 与优化器创建分离。固定 token 比较衰减函数，优先检查最终 LR 与续训相位。|
|[097 MaxText](projects/097.md)|D|实现或配置定位|MaxText 从预训练入口选 train 函数，依赖 JAX 分片。只借鉴静态形状检查和重编译统计。|
|[098 Levanter](projects/098.md)|D|实现或配置定位|Levanter 把 TrainerConfig 与初始化分离。JAX 轴划分暂不迁移到单卡 PyTorch。|
|[099 modded-nanogpt](projects/099.md)|F|实现或配置定位|当前短赛道使用 ANVIL 与 Adam。必须区分历史 Muon 版本，不能把赛道时间作为中文收敛依据。|
|[100 Chinese-LLaMA-Alpaca](projects/100.md)|F|实现或配置定位|run_clm_pt_with_peft 是中文继续训练路径。对照扩词后的输入与输出层可训练性，保留原有词表。|
|[101 QLoRA](projects/101.md)|F|实现或配置定位|QLoRA 的 train 与最近检查点发现适合微调。需单独验证量化误差和优化器兼容，禁止替换从零训练。|
|[102 OpenELM](projects/102.md)|F|实现或配置定位|CoreNet GeneralGPTModel 分离 FFN 与解码块，适合对照逐层宽度。先绑定 OpenELM 具体配置。|
|[103 FastChat / Vicuna Training](projects/103.md)|F|实现或配置定位|FastChat 的 LazySupervisedDataset 支持惰性样本构造。重点比较截断后是否仍有可监督回复。|
|[104 Alpaca-LoRA](projects/104.md)|F|实现或配置定位|Alpaca-LoRA 的 train 适合小参数微调对照，需分开计算可训练参数、激活与冻结权重显存。|
|[105 AReaL](projects/105.md)|F|实现或配置定位|AReaL 的 GSM8K 示例串起可核验奖励。只迁移独立算术验证思路，检查奖励泄漏。|
|[106 slime](projects/106.md)|D|实现或配置定位|slime 的 train 协调 rollout 和更新。异步权重同步需要版本号约束，单卡先不启用。|
|[107 ROLL](projects/107.md)|D|实现或配置定位|ROLL 的 RLVRPipeline 包含数据预处理和编码。研究答案格式与奖励边界，不移植多机引擎。|
|[108 DAPO](projects/108.md)|F|实现或配置定位|DAPO 发布仓当前定位到 AIME 评测，算法训练另查 verl。评测 verify 不能当作原训练实现。|
|[109 DPO（Direct Preference Optimization）](projects/109.md)|A|实现或配置定位|经典 DPO 对 chosen 与 rejected 两条条件概率差计算偏好损失。本地独立 FP64 数学对照见算法复核。|
|[110 MiniLLM](projects/110.md)|F|实现或配置定位|MiniLLM 的训练入口构造教师模型，涉及策略采样。现有 Qwen4 文本 KD 不等同于在线逆 KL。|
|[111 MiniPLM](projects/111.md)|F|实现或配置定位|MiniPLM 官方仓按小模型和大模型损失差筛选数据。需同样本同口径，优先离线验证中文效果。|
|[112 Agent Lightning](projects/112.md)|D|实现或配置定位|AgentLightningRayPPOTrainer 扩展分布式 PPO。保留工具轨迹审计思路，默认不引入执行服务。|
|[113 Baichuan2](projects/113.md)|F|实现或配置定位|Baichuan2 的 SupervisedDataset 面向指令微调。检查对话掩码和保留符号，无法推定基座训练。|
|[114 Dolly 2.0](projects/114.md)|F|实现或配置定位|Dolly 的 preprocess_dataset 在训练前构造指令样本。对照回答区域和过长样本过滤。|
|[115 H2O LLM Studio](projects/115.md)|F|实现或配置定位|H2O 的 run_train 和 run_eval 独立。可借鉴失败时保留评测证据，不增加图形平台依赖。|
|[116 Ludwig](projects/116.md)|F|实现或配置定位|Ludwig 的 Trainer 和 RemoteTrainer 分开。可借鉴远程任务状态记录，本地不需要远端运行。|
|[117 trlX](projects/117.md)|D|实现或配置定位|trlX 的 AcceleratePPOTrainer 依赖额外包装与参考策略。先查奖励归一化及截断偏差。|
|[118 Amber](projects/118.md)|F|实现或配置定位|Amber 的 main.py 与阶段权重一起支持研究训练轨迹。建议保存相同验证协议下的阶段增益。|
|[119 Self-LLM](projects/119.md)|F|实现或配置定位|Self-LLM 是多模型案例集合。仅核对 MiniCPM 微调脚本，不能视为统一基座训练实现。|
|[120 OLMo 3](projects/120.md)|F|实现或配置定位|OLMo3-7B 入口显式分开数据、训练模块和训练器配置。适合增加阶段消耗预算核验。|
|[121 SmolLM3](projects/121.md)|F|实现或配置定位|SmolLM3 给出 8T 阶段和 4K 到 32K 的配方。先以 12K 做短长双验证，未复现其算力和数据。|
|[122 YuLan-Mini](projects/122.md)|F|实现或配置定位|YuLan-Mini 的 train 串联 prepare_data 和模型分词器创建。研究按数据质量控制重复轮数。|
|[123 Lucie-7B](projects/123.md)|F|实现或配置定位|Lucie 训练目录的权重采集脚本管理数据源和权重。配比账本可用，外部 Megatron 分支仍须固定。|
|[124 Instella](projects/124.md)|F|实现或配置定位|Instella 的 scripts/train.py 是训练入口。先对照记录的数据混合和恢复粒度，不能直接借用 AMD 内核结论。|
|[125 Moxin-LLM](projects/125.md)|F|实现或配置定位|Moxin 的 pretrain 具有独立 save/load。适合核验恢复后下一批样本，后训练需另查实现。|
|[126 Poro-34B](projects/126.md)|D|实现或配置定位|Poro 候选 LUMI 分支提供 GPT 前向和损失。需确认公开检查点对应分支，硬件配方不直接引入。|
|[127 OpenChatKit](projects/127.md)|D|实现或配置定位|OpenChatKit 的 dist_clm_train 将步数计算与训练循环分离。研究尾批处理，不复制并行依赖。|
|[128 Open-Reasoner-Zero](projects/128.md)|D|实现或配置定位|小尺寸 PPO 实验配置连接 RayPPOTrainer。借鉴组内奖励审计，暂不启用多角色服务。|
|[129 Skywork-OR1](projects/129.md)|F|实现或配置定位|OR1 仓内 verl 分支有 KL 惩罚和策略损失。需区分该分支和当前上游的奖励实现。|
|[130 T5X](projects/130.md)|D|实现或配置定位|T5X 的动作机制分离早停与非有限值终止。保留本地异常退出证据，JAX 状态不兼容。|
|[131 Oumi](projects/131.md)|F|实现或配置定位|Oumi 以 train 统一分发训练。审查配置覆盖与数据身份绑定，避免添加第二套执行器。|
|[132 NeMo-Aligner](projects/132.md)|D|实现或配置定位|NeMo-Aligner 的 PPOTrainer 计算 rollout 微批。已归档，先对照采样批界与奖励计数。|
|[133 K2-Horizon](projects/133.md)|F|关联来源|IFM/K2-Horizon-32B 有模型卡。同名仓候选失败，数据导航工具不足以证明复现从零训练。|
|[134 OLMo-Hybrid-7B](projects/134.md)|D|实现或配置定位|OLMo-hybrid-7B 独有训练配方。混合层改变状态递推，单独测短上下文和 KV 等价后再考虑。|
|[135 DBRX](projects/135.md)|D|关联来源|DBRX 在 Transformers 可核对模型实现。LLM Foundry 是另一个通用框架入口，不能推断原始 MoE 训练。|
|[136 ART（Agent Reinforcement Trainer）](projects/136.md)|D|实现或配置定位|ART 的 Megatron 更新入口区分 SFT 与其他训练步。多模型调度额外占显存，优先离线实验。|
|[137 RLinf](projects/137.md)|D|实现或配置定位|RLinf 的 AgentPPORunner 管理智能体 PPO。评估工具超时样本如何进入优势计算，暂不接服务。|
|[138 Tunix](projects/138.md)|D|实现或配置定位|Tunix 的 GRPOLearner 是 JAX 训练组件。保留可验证奖励思路，不切换 CUDA 后端。|
|[139 SEA-LION v1](projects/139.md)|F|实现或配置定位|SEA-LION v1 有独立 3B 预训练启动器。评估多语种配额与中文验证集质量，需追到下层执行器。|
|[140 mistral-finetune](projects/140.md)|F|实现或配置定位|mistral-finetune 的 train 入口面向已有权重。归档后仍可参照 LoRA，不能恢复原始预训练过程。|
|[141 NeMo AutoModel](projects/141.md)|D|实现或配置定位|AutoModel 的 llm_pretrain 示例给出训练入口，实际执行依赖 NVIDIA 配方框架。单卡不叠加运行时。|
|[142 FinGPT](projects/142.md)|F|实现或配置定位|FinGPT Forecaster 分离 LoRA 和生成回调。适合按时间划分数据以防未来信息泄漏。|
|[143 OpenChat](projects/143.md)|F|实现或配置定位|OpenChat 的 calculate_auto_lr 与 DeepSpeed 训练相连。核对有效批量后才考虑迁移缩放规则。|
|[144 AlpacaFarm](projects/144.md)|D|实现或配置定位|AlpacaFarm 将 PPOTrainer 与模型和分词器构造分开。多角色训练不作为单卡主流程。|
|[145 Instruction Pre-Training / InstructLM](projects/145.md)|F|实现或配置定位|Instruction Pre-Training 的 read_compre_pt 格式化问答。可用来设计同文多任务对照，先隔离验证来源。|
|[146 LLM-jp / llm-jp-pretrain-scripts](projects/146.md)|D|实现或配置定位|llm-jp 的 CPT 启动器绑定集群资源和学习率试验。只借鉴分阶段记录，暂不迁移调度系统。|
|[147 fairseq2](projects/147.md)|F|实现或配置定位|fairseq2 的 Trainer 设置更新钩子。核查异常钩子能否影响已提交步或重复调用。|
|[148 Qwen（Qwen1 / Qwen2 系列）](projects/148.md)|F|实现或配置定位|Qwen 一代 finetune 提供惰性样本和对话训练。旧模板不适用于后续每个版本，保持教师格式独立。|
|[149 LMFlow](projects/149.md)|F|实现或配置定位|LMFlow 的 finetune 入口经参数选择数据和模型。优先对照导出及重载一致性。|
|[150 Firefly](projects/150.md)|F|实现或配置定位|Firefly 的 train 同时提供 DPO 数据构造和部件初始化。补查同一提示下的长回复截断。|
|[151 FlagEmbedding](projects/151.md)|F|实现或配置定位|FlagEmbedding 的重排训练器与第 56 项的嵌入训练器职责不同。可作离线清洗对照，需独立相关性标注。|
|[152 Soup](projects/152.md)|F|实现或配置定位|Soup 包含 DPOTrainerWrapper，不能据 CLI 数量推断训练正确性。核查实际选择的下游后端。|
|[153 MedicalGPT](projects/153.md)|F|实现或配置定位|MedicalGPT 的 pretraining.py 可挑选线性层。优先研究领域语料重复和去污染，不推断医学能力。|
|[154 PaddleFormers](projects/154.md)|D|实现或配置定位|PaddleFormers 有独立 Trainer，需跨框架状态转换。只对照训练阶段校验。|
|[155 EasyLM](projects/155.md)|D|实现或配置定位|EasyLM 的 llama_train 是 JAX 预训练入口。与 OpenLLaMA 发布仓交叉核查，不能直接移入 PyTorch。|
|[156 Train LLM from Scratch](projects/156.md)|F|实现或配置定位|教程库有配置解析和训练脚本，区分旧路径与新入口。用小样本检查随机初始化后是否更新。|
|[157 BELLE](projects/157.md)|F|实现或配置定位|BELLE 明确区分预训练、SFT、奖励及偏好入口。优先核验中文轮次掩码。|
|[158 Fengshenbang-LM（封神榜）](projects/158.md)|D|实现或配置定位|封神榜 BERT 示例含 DataCollate 和定制检查点。非自回归目标，仅作批处理反例。|
|[159 Llama-Chinese](projects/159.md)|F|实现或配置定位|Llama-Chinese 的 pretrain_clm 提供继续预训练配置，和 SFT 分目录。先检查语料边界与 tokenizer 兼容。|
|[160 Salamandra](projects/160.md)|F|实现或配置定位|Salamandra 给出 2B 配置和启动器，底层训练依赖外部框架。研究不同语言的采样预算。|
|[161 Bielik（ALLaMo 训练项目）](projects/161.md)|F|实现或配置定位|ALLaMo 的 train 入口可对照小语言模型流程，Bielik 特定权重对应的训练版本需补证。|
|[162 K2-V2](projects/162.md)|D|实现或配置定位|K2-V2 的 pretrain_llm360 组装数据配置和分片供应器。多机代码只作按 rank 采样参照。|
|[163 minGPT](projects/163.md)|E|实现或配置定位|minGPT 的 Trainer 和 GPT 适合核对最小因果链。保留本地完整恢复、文档边界和混合精度管理。|
|[164 MiniCPM5（1B / 2B）](projects/164.md)|F|关联来源|MiniCPM5 的 1B 和 2B 分批发布。共用家族微调代码，不把数据开放等同全阶段复现。|
|[165 OLMo 3（7B / 32B）](projects/165.md)|F|关联来源|单列 OLMo3 7B 和 32B。已读 7B 配方，不能按比例套用 32B 优化器设置。|
|[166 SmolLM3（3B）](projects/166.md)|F|关联来源|SmolLM3 3B 对照 stage1 和长上下文配方。单卡先控制 12K 目标与短集损失。|
|[167 Qwen3（0.6B–235B）](projects/167.md)|F|关联来源|Qwen3 系列覆盖不同结构与规模。仅核实适配路径，不将 MoE 配方变成本地 Dense 默认。|
|[168 InternLM3（8B）](projects/168.md)|F|关联来源|InternLM3 8B 发布和 InternEvo 训练框架分开。核验具体配置后再比较训练数据配比。|
|[169 OLMo 2（7B / 13B / 32B）](projects/169.md)|F|关联来源|OLMo2 在 OLMo 库有通用训练循环。7B、13B 和 32B 的阶段预算需独立匹配。|
|[170 Llama 3.3（70B）](projects/170.md)|D|实现或配置定位|Llama 3.3 70B 已核对家族模型与微调入口。完整基座权重超单卡预算，不默认加载。|
|[171 SmolLM2（135M / 360M / 1.7B）](projects/171.md)|F|实现或配置定位|SmolLM2 135M 有小尺寸配置，优先作为本地 d6 的参数量邻近参照。需同一 tokenizer 和训练步数。|
|[172 Llama 3.2 Text（1B / 3B）](projects/172.md)|F|关联来源|Llama 3.2 Text 需区分 1B 和 3B。模型实现和 Cookbook 微调不可替代实际蒸馏配方。|
|[173 Qwen2.5（0.5B–72B）](projects/173.md)|F|关联来源|Qwen2.5 旧仓地址重定向。用版本模型卡核对模板，通用 Swift 入口仅作后训练参照。|
|[174 MiniCPM3（4B）](projects/174.md)|F|关联来源|MiniCPM3 4B 需核实旧模型接口，不能假定新家族微调文件直接兼容。|
|[175 Llama 3.1（8B / 70B / 405B）](projects/175.md)|D|关联来源|Llama 3.1 大尺寸配置不宜直接引入。只对照旋转位置和 KV 头设置，不推断长程稳定性。|
|[176 Mistral-Nemo（12B）](projects/176.md)|F|实现或配置定位|Mistral-Nemo 的推理模型和微调脚本分仓。研究词表与推理接口，预训练配方未据此确认。|
|[177 InternLM2.5（1.8B / 7B / 20B）](projects/177.md)|F|关联来源|InternLM2.5 按 1.8B、7B、20B 分开记录。只参照 InternEvo 训练入口，不复用未经核对的配置。|
|[178 SmolLM（135M / 360M / 1.7B）](projects/178.md)|F|实现或配置定位|SmolLM 初代 360M 配方可对照小模型学习率和数据预算，禁止与二代数据比例混算。|
|[179 Qwen2](projects/179.md)|F|关联来源|Qwen2 旧地址跳转 Qwen3。需以历史分词器和聊天模板精确复现旧版。|
|[180 Mistral 7B v0.3](projects/180.md)|F|关联来源|Mistral 7B v0.3 只参照家族推理与微调。单卡先确认分词器版本和真实可用显存。|
|[181 Llama 3](projects/181.md)|F|实现或配置定位|Llama 3 的 model.py 是模型参考实现。可对照 KV 写入，不声称获得预训练脚本。|
|[182 Mixtral 8x22B](projects/182.md)|D|关联来源|Mixtral 8×22B 的专家权重驻留与激活量不同。推理实现不作为 Dense 训练配方。|
|[183 StarCoder2（3B / 7B / 15B）](projects/183.md)|F|关联来源|StarCoder2 的 finetune 与 Megatron 分支需区分。按仓库分组隔离代码评测污染。|
|[184 Qwen1.5](projects/184.md)|F|关联来源|Qwen1.5 旧地址跳转，不能由现主分支断言旧版本训练模板或配方。|
|[185 OLMo（1B / 7B / 13B）](projects/185.md)|F|关联来源|OLMo 初代可核实 1B、7B。表中 13B 暂不归入初代，另看 OLMo2。|
|[186 InternLM2](projects/186.md)|F|关联来源|InternLM2 需要旧版本配方，当前家族文档只作入口定位。|
|[187 Mixtral 8x7B](projects/187.md)|D|关联来源|Mixtral 8×7B 涉及专家路由。先估驻留显存和路由负载，保留 Dense 基线。|
|[188 InternLM（初代 7B / 20B）](projects/188.md)|F|关联来源|初代 InternLM 7B 和 20B 应与后续版本分开对照，先核实分词器和训练参数。|
|[189 Qwen1](projects/189.md)|F|关联来源|Qwen1 有 finetune 入口，不能从该文件还原完整基座训练。|
|[190 Llama 2](projects/190.md)|F|实现或配置定位|Llama 2 参考模型与后续 Cookbook 分离。验证 GQA 是否对应具体尺寸后再作显存比较。|
|[191 StarCoder（15.5B）](projects/191.md)|F|实现或配置定位|StarCoder 15.5B 有独立 finetune 脚本。检查代码训练数据去污染，不能推定基座训练完全公开。|
|[192 Qwen4-35B-A3B](projects/192.md)|A|关联来源|Qwen4-35B-A3B 作为离线文本教师保留。分开验证提示、输出来源和划分，未将其完整权重载入单卡。|
|[193 DeepSeek-V4.1-Flash](projects/193.md)|D|关联来源|DeepSeek-V4.1-Flash 有模型卡和外部训练示例。核对多模态边界，集群全参示例不作本地默认。|
|[194 Qwen3.8（27B / Flash-Next）](projects/194.md)|F|关联来源|Qwen3.8-27B 与 Flash-Next 分开。没有把服务目录中未确认的 CPT 支持当作可复现训练代码。|
|[195 Qwen3.6（27B）](projects/195.md)|F|关联来源|Qwen3.6-27B 与 35B-A3B 不同。先核实发布日期和微调示例型号，保留独立文本抽取。|
|[196 Qwen3.5（4B / 9B / 27B）](projects/196.md)|F|关联来源|Qwen3.5 4B、9B 和 27B 分批发布。以模型卡和具体后训练入口核实，不能推断预训练配方。|
