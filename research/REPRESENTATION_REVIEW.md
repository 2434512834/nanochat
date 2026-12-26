# 第 56–73 项 · 向量检索、小模型与后训练源码复核

**18 项逐项核对，10 项核到训练或微调入口，8 项只核到权重、实现、评测或配方。** 本文按工作簿顺序使用 [catalog.json](catalog.json) 的 id，Excel 行号为 id + 1。核验对象为公开官方技术材料和项目本地代码。核对日期为 2026-12-24。只读查看公开源码，未运行外部代码、安装外部模型或修改原始清单。没有用模型榜单替代本地测试。

## 身份与范围

- 原表 56、57、58、59、60、61、64、66 的链接分别指向 DCLM、InternEvo、InternLM、CPM-Bee、CPM-Ant、ChatGLM3、Yi、ms-swift，均不能直接说明本行项目。其余 10 行原链接为空。原数据保留。[M3E 模型卡](https://huggingface.co/moka-ai/m3e-base) 指明 MokaAI，[Conan 论文首页](https://arxiv.org/pdf/2408.15710) 列出北京大学和腾讯 PCG BAC，[Jina-ColBERT-v2 模型卡](https://huggingface.co/jinaai/jina-colbert-v2) 明确由 Jina AI 训练。上述三行分别纠正 67、69、73 的厂商归属。
- 训练证据分为两组。56、60、61、62、63、64、65、66、67、72 找到训练器、实际脚本或官方可执行微调命令，其中 61、62 的仓库级 SFT 只能证明存在微调实现。57、58、59、68、69、70、71、73 缺可确认的原项目训练入口。模型仓库提供的通用第三方微调按钮、配置中的预训练类、托管推理代码、评测脚本和论文均不能单独证明复现原始训练。
- 维护状态以可核对的明确声明为准。第 65 项 Open-R1 已宣布停止维护。其余项目在本轮均能访问下列官方材料，单个分支可读不保证仍接受贡献。未逐个核对所有子版本发布频率、依赖锁和兼容矩阵。链接中的 main、master、dev 为可变分支，正式移植前应固化文件和版本指纹。
- 本地 [GPT](../nanochat/gpt.py) 的目标是因果语言建模。[固定集严格重叠检查](../eval/fixed_scoring.py) 处理已知训练哈希，[长上下文探针](../eval/context_probes.py) 测模型在输入中查找记录，[独立分词实验](../实验报告/研究对照/TOKENIZER_EXPERIMENT.md) 测编码和监督。均未包含独立双塔向量训练与向量库服务。下文的检索方法只考虑作为离线数据检查和评测候选，语义相似度不能直接充当训练泄漏判据。

## 56–60 · 基础检索与表示

### 56 · BAAI BGE / BGE-M3

**核到统一微调。** [模型卡](https://huggingface.co/BAAI/bge-m3) 区分长上下文底座、无监督版本和统一微调版本。[M3 入口](https://raw.githubusercontent.com/FlagOpen/FlagEmbedding/master/FlagEmbedding/finetune/embedder/encoder_only/m3/__main__.py) 构造参数及 runner，[模型 forward](https://raw.githubusercontent.com/FlagOpen/FlagEmbedding/master/FlagEmbedding/finetune/embedder/encoder_only/m3/modeling.py) 可根据数据类型选择批内、跨设备或关闭批内负例，结合稠密、词项稀疏、多向量及教师分数。此处没有核到完整预训练重放所需的所有数据和状态。

**C，难度中。** 在中文近重复审查中分别保留稠密召回和精确词项重叠，先核算人工确认率和漏检率。多向量存储随文档长度增加，首轮不用。候选按原始样本 ID 汇总，不能代替 SHA 检查。

### 57 · Microsoft E5 / multilingual-E5

**公开权重、论文与评测。** [微软 e5 目录](https://github.com/microsoft/unilm/tree/master/e5) 和 [scripts 目录](https://github.com/microsoft/unilm/tree/master/e5/scripts) 可见两类 MTEB 评测脚本。[实际评测编码](https://raw.githubusercontent.com/microsoft/unilm/master/e5/mteb_beir_eval.py) 对输出按掩码池化。[multilingual-e5-large](https://huggingface.co/intfloat/multilingual-e5-large) 规定检索两侧的 query / passage 前缀，[报告](https://arxiv.org/abs/2402.05672) 说明预训练与监督微调。已核目录不足以支撑原表的完整训练脚本结论。

**C，难度低。** 先对固定中文查询和文档记录前缀、池化、截断、归一化和版本。前缀不一致会造成分数漂移，不能混用不同预处理的向量缓存。

### 58 · Alibaba GTE

**分版本查证。** [早期 thenlper/gte-large](https://huggingface.co/thenlper/gte-large) 是英语版本，限制 512 token。[多阶段对比训练论文](https://arxiv.org/abs/2308.03281) 与 [mGTE 论文](https://arxiv.org/abs/2407.19669) 对应不同阶段。后者的 [Alibaba-NLP/gte-multilingual-base](https://huggingface.co/Alibaba-NLP/gte-multilingual-base) 为多语言编码器，声明最长 8,192 token。[官方模型代码](https://huggingface.co/Alibaba-NLP/new-impl/raw/main/modeling.py) 有独立的 Attention 与 SDPA 路径。[gte_embedding.py 的 _encode](https://huggingface.co/Alibaba-NLP/gte-multilingual-base/raw/main/scripts/gte_embedding.py) 截取首位置指定维度后进行可选归一化，用 ReLU 处理词项权重，在同一输入对上计算稀疏及稠密分数。未核到对应模型的端到端训练器、完整矿样过程或优化器恢复实现。

**C，难度中。** 中文对话中实体、数字和标点容易影响意义。将实体精确命中与语义召回独立计分，调整权重时单独保留数字只差一位的负例。该模型的 8K 能力不能作为本地 12K 因果模型的有效长度证据。

### 59 · Jina AI Jina Embeddings v2 / v3

**核到骨干及任务适配器。** [v2 英文版](https://huggingface.co/jinaai/jina-embeddings-v2-base-en) 使用 BERT 和 ALiBi，卡片区分训练长度和外推长度，中文应单独查看 [v2 中英版](https://huggingface.co/jinaai/jina-embeddings-v2-base-zh)。[v2 实现](https://huggingface.co/jinaai/jina-bert-implementation/raw/main/modeling_bert.py) 包含 JinaBertSelfAttention。[v3 配置](https://huggingface.co/jinaai/jina-embeddings-v3/raw/main/config.json) 指向 XLMRobertaLoRA，[实现](https://huggingface.co/jinaai/xlm-roberta-flash-implementation/blob/main/modeling_lora.py) 区分加载已有适配器与创建新适配器。[v3 报告](https://arxiv.org/abs/2409.10173) 说明多任务学习，[模型卡](https://huggingface.co/jinaai/jina-embeddings-v3) 记录了历史上先归一化再截维导致非单位范数的问题。未确认能重现二者完整训练过程的官方脚本。

**C，难度低至中。** 若试验低维索引，先截维再归一化，检查零向量与单位范数。缓存身份必须包含任务、适配器、输出维度和截断顺序。不要用 v2 的 ALiBi 外推替换当前 RoPE 基线。

### 60 · Stanford FutureData ColBERT / ColBERTv2

**核到训练与评分源码。** [项目](https://github.com/stanford-futuredata/ColBERT) 提供检索与索引。[training.py](https://raw.githubusercontent.com/stanford-futuredata/ColBERT/main/colbert/training/training.py) 的 train 组织三元组、AdamW、教师分布 KL 或分类交叉熵和检查点。[colbert.py](https://raw.githubusercontent.com/stanford-futuredata/ColBERT/main/colbert/modeling/colbert.py) 的 colbert_score_reduce 对文档有效 token 取最大相似度并聚合查询分数。存在训练器仍不能保证重跑出完整官方版本等价的索引或模型。

**D，完整索引难度高。** 长文逐 token 打分成本随查询长、文档长和候选数增加。可在少量候选上评测细粒度匹配，先确认填充不参与最大值及全屏蔽行的输出，再考虑扩大规模。

## 61–65 · 小模型、训练框架及嵌入微调

### 61 · OpenBMB MiniCPM5

**训练阶段证据强，完整训练入口未闭合。** [官方版本表](https://github.com/OpenBMB/MiniCPM) 将 1B、2B Dense 和 15B-A2.5B MoE 分开列出。[2B 卡片](https://huggingface.co/openbmb/MiniCPM5-2B) 明列 Base、Midtrain、SFT 和最终阶段，[1B 卡片](https://huggingface.co/openbmb/MiniCPM5-1B) 说明基础、中期、SFT、RL 和在线策略蒸馏训练。不能将不同尺寸的发布检查点清单相互套用。[仓库微调实现](https://raw.githubusercontent.com/OpenBMB/MiniCPM/main/finetune/finetune.py) 有 SupervisedDataset、模型加载及 Trainer.train，未运行确认其对每个 MiniCPM5 版本的兼容性。部分数据和阶段权重不能还原完整原始数据顺序、调度、优化器及采样状态。

**A / F，阶段评价难度低，在线蒸馏高。** 对照本地 [training_cycle](../scripts/training_cycle.py) 和 [蒸馏路径](../nanochat/training_routes/distillation.py)，保留阶段边界，逐阶段固定同一套中文能力题并报告遗忘。教师固定生成的离线数据与学生当前策略采样的在线蒸馏需分别计数。先用 Dense，不迁移 MoE。

### 62 · OpenBMB MiniCPM4 / 4.1

**核到稀疏注意力实现与仓库级微调。** [MiniCPM4.1-8B](https://huggingface.co/openbmb/MiniCPM4.1-8B) 与 [模型源码](https://huggingface.co/openbmb/MiniCPM4.1-8B/raw/main/modeling_minicpm.py) 对应可训练稀疏路径，源码构建块分数，取 top-k，排序后交给稀疏注意力，并使用独立缓存接口。[InfLLM-V2 论文](https://arxiv.org/abs/2509.24663) 解释稠密与稀疏切换。[通用微调脚本](https://raw.githubusercontent.com/OpenBMB/MiniCPM/main/finetune/finetune.py) 不足以证明各版本全程使用同一稀疏内核。本次仅对 4.1-8B 核到这一模型源码，4-8B 的相同原始链接未验证成功。

**F，难度高。** 保留本地 [注意力分派](../nanochat/flash_attention.py) 和 12K 首目标。只有在短段全注意力、长段选块、跨文档边界、逐 token 缓存与反向梯度均有对照后才评估新内核。未核验 InfLLM-V2 在 4060 Ti、3090 的兼容性。

### 63 · StepFun SteptronOss

**核到真实训练实验，源码在 dev 分支。** [官方说明](https://github.com/stepfun-ai/SteptronOss) 与 [启动器](https://raw.githubusercontent.com/stepfun-ai/SteptronOss/dev/tools/mp_run.py) 区分单任务和多角色调度。[SFT 实验](https://raw.githubusercontent.com/stepfun-ai/SteptronOss/dev/playground/sft/step3/step3p5_flash_sft_step3_data_muon.py) 定义资源、并行分层和 Muon 配置。[数学 RLVR 实验](https://raw.githubusercontent.com/stepfun-ai/SteptronOss/dev/playground/rlvr/qwen3_1p5b_rlvr_math.py) 根据 cu_seqlens 和生成掩码切分轨迹，在最后有效生成位置写奖励并计算 GAE，按角色启动。[评测实验](https://raw.githubusercontent.com/stepfun-ai/SteptronOss/dev/playground/eval/step3p5/step3p5_eval_simple_benchmarks.py) 独立配置。看到了示例和调用链，未重建对应算力和服务。

**B，难度中。** 将本地 RL 奖励归因检查拆到请求 ID、有效生成掩码和终止原因，重点测空轨迹、工具强制片段、截断回复和失败重试。GAE 依赖价值估计，不能与本地组内相对优势直接互换。单卡不强制引入多角色部署。

### 64 · Alibaba Qwen3-Embedding / Qwen3-Reranker

**官方文档可执行微调，实际依赖外部训练框架。** [嵌入卡](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) 与 [重排卡](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) 区分候选召回和相关性判断。[项目实现示例](https://github.com/QwenLM/Qwen3-Embedding) 有指令模板与末位置池化。[官方 SWIFT 指南](https://raw.githubusercontent.com/QwenLM/Qwen3-Embedding/main/docs/training/SWIFT.md) 给出 query、正负样本和 InfoNCE 的完整命令，另给生成式重排任务的点式和列表式配置。该路径可用于微调，未确认原始预训练全配方。

**C，难度中。** 对同一批中文高相似候选先召回后重排，分别记录召回缺失及重排名次变化。分开模板、标签和长度预算，不能将重排概率直接并入本地语言模型奖励。

### 65 · Hugging Face TRL / Open-R1

**两个项目分开判断。** [Open-R1 顶部公告](https://raw.githubusercontent.com/huggingface/open-r1/main/README.md) 明示已停止维护，历史 [SFT](https://raw.githubusercontent.com/huggingface/open-r1/main/src/open_r1/sft.py) 和 [GRPO](https://raw.githubusercontent.com/huggingface/open-r1/main/src/open_r1/grpo.py) 脚本仍可读。后者组装奖励和模型参数后调用 [TRL GRPOTrainer](https://raw.githubusercontent.com/huggingface/trl/main/trl/trainer/grpo_trainer.py)。训练能力由 TRL 提供，涉及采样、逐 token 概率和策略修正。不能把该工程算成可完整复现原始 R1 的从零预训练仓库。

**A / B，难度中。** 本地 [policy.py](../nanochat/training_routes/policy.py) 已有分组优势、上下界裁剪、可选 KL 和动态重试，优先比对生成掩码、组内方差为零、跨批归一化和恢复后的旧策略概率。单独固定奖励实现与模板指纹，暂不整体搬入 Trainer。

## 66–73 · 训练工具与分模型复核

### 66 · Hugging Face Sentence Transformers

**核到通用训练器和损失。** [SentenceTransformerTrainer](https://raw.githubusercontent.com/huggingface/sentence-transformers/main/sentence_transformers/sentence_transformer/trainer.py) 接入数据与回调。[MultipleNegativesRankingLoss](https://raw.githubusercontent.com/huggingface/sentence-transformers/main/sentence_transformers/sentence_transformer/losses/multiple_negatives_ranking.py) 接收样本对或多元组，利用同批候选，支持跨设备收集。可复用训练算法与任一第三方权重的确切训练过程是两个证据层次。

**C，难度中。** 建立同义句语义组，采样时防止同一问题的多个有效答案被当成彼此负例。先做单机组内检验，跨设备后再验不足批、不同 rank 样本数和通信开销。不能将对比目标直接代替因果交叉熵。

### 67 · MokaAI M3E

**厂商修正，有直接训练证据。** [模型卡](https://huggingface.co/moka-ai/m3e-base) 明确说明发布方，并指向 [uniem 的 train_m3e.py](https://raw.githubusercontent.com/wangyuxinwhy/uniem/main/scripts/train_m3e.py)。该脚本读取落盘数据集，创建 Accelerator、成对批内负样本模型、温度和优化器，最终调用 Trainer.train。[FineTuner](https://raw.githubusercontent.com/wangyuxinwhy/uniem/main/uniem/finetuner.py) 是另一条适配入口。未核验训练脚本依赖的全部本地数据能否公开取得，不能保证原权重可重建。

**C，难度中。** 真正值得对照的是中文样本对采样和负例构造。先从训练分区内部建立问答正对，按问题语义组隔离验证集，记录批次去重和温度。对话中的其他回答不天然是错误答案。

### 68 · 网易有道 BCE Embedding / BCE Reranker

**核到编码和重排。** [BCEmbedding](https://github.com/netease-youdao/BCEmbedding) 对应 [embedding 权重](https://huggingface.co/maidalun1020/bce-embedding-base_v1) 与 [reranker 权重](https://huggingface.co/maidalun1020/bce-reranker-base_v1)。[embedding.py](https://raw.githubusercontent.com/netease-youdao/BCEmbedding/master/BCEmbedding/models/embedding.py) 支持 CLS 和均值池化，[reranker.py](https://raw.githubusercontent.com/netease-youdao/BCEmbedding/master/BCEmbedding/models/reranker.py) 有 compute_score 及 rerank，[utils.py](https://raw.githubusercontent.com/netease-youdao/BCEmbedding/master/BCEmbedding/models/utils.py) 负责分段预处理。未核到原训练器，不能仅凭包可安装就写成开放训练脚本。

**C，难度低至中。** 中文长文重排时保留源文档 ID、片段偏移与最高分命中位置，按文档去重，比较首片截断和分段策略。结果只用于人工审查候选。

### 69 · TencentBAC Conan-embedding

**厂商修正，核到配方和模型结构。** [模型卡](https://huggingface.co/TencentBAC/Conan-embedding-v1)、[BERT 配置](https://huggingface.co/TencentBAC/Conan-embedding-v1/raw/main/config.json) 与 [均值池化配置](https://huggingface.co/TencentBAC/Conan-embedding-v1/blob/main/1_Pooling/config.json) 共同确定版本。[技术论文](https://arxiv.org/abs/2408.15710) 讨论训练中更新难负例，跨 GPU 平衡多个任务的负样本规模，以及提示与回答配对。已见配置和方法，未核到作者发布、可运行的同版动态挖掘与跨卡损失训练器。

**F，难度中至高。** 单卡只试离线分轮更新难负例，通过独立版本号记录候选、教师和旧模型。先人工校验高分负例中的同义答案比例，再决定是否增加并行采样。不能用扩大梯度累积步数模拟同时可见的跨卡负例池。

### 70 · NVIDIA NV-Embed

**核到 NV-Embed-v2 自定义模型实现。** [模型卡](https://huggingface.co/nvidia/NV-Embed-v2) 与 [论文](https://arxiv.org/abs/2405.17428) 说明潜向量池化及分阶段对比训练。[modeling_nvembed.py](https://huggingface.co/nvidia/NV-Embed-v2/raw/main/modeling_nvembed.py) 的 BidirectionalMistralModel 关闭层内因果选项，LatentAttentionModel 注册可学习的潜向量和交叉注意力。官方卡片有访问与使用条件说明。未核到同版本全套训练数据编排和训练器，未尝试加载受限权重。

**D，难度高。** 直接关闭本地 GPT 的因果约束会让下一词预测读取未来 token。若需要检索表示，只考虑隔离的编码分支，先测未来 token 扰动对语言模型前缀 logits 的影响和独立内存占用。

### 71 · Snowflake Arctic-Embed

**核到评测与压缩方法。** [官方项目](https://github.com/Snowflake-Labs/arctic-embed) 的 [src 目录](https://github.com/Snowflake-Labs/arctic-embed/tree/main/src) 可见通用和检索 MTEB 脚本，[mteb_retrieval.py](https://raw.githubusercontent.com/Snowflake-Labs/arctic-embed/main/src/mteb_retrieval.py) 分别编码查询和语料。[2.0 卡片](https://huggingface.co/Snowflake/snowflake-arctic-embed-l-v2.0) 与 [论文](https://arxiv.org/abs/2412.04506) 说明多语言、嵌套维度训练和压缩。未核到原始完整训练脚本。

**F，难度中。** 只对声明支持嵌套维度的向量比较维度、精度、索引字节和 Recall@k。向量压缩收益不应外推为本地 GPT 权重量化、KV 压缩或训练显存收益。

### 72 · BAAI BGE-en-icl / BGE-Multilingual-Gemma2

**核到两条明确的微调入口。** [en-icl 卡片](https://huggingface.co/BAAI/bge-en-icl) 采用示例增强查询，[Gemma2 卡片](https://huggingface.co/BAAI/bge-multilingual-gemma2) 则为多语言 Gemma-2-9B 表示模型。[微调说明](https://raw.githubusercontent.com/FlagOpen/FlagEmbedding/master/examples/finetune/embedder/README.md) 分别指定 decoder_only.icl 和 decoder_only.base。前者可查 [样本分组源码](https://github.com/FlagOpen/FlagEmbedding/blob/master/FlagEmbedding/finetune/embedder/decoder_only/icl/dataset.py)，后者 [模型代码](https://raw.githubusercontent.com/FlagOpen/FlagEmbedding/master/FlagEmbedding/finetune/embedder/decoder_only/base/modeling.py) 支持末位置池化、相似度打分和交叉熵。ICL 的原始入口文本本轮未直取成功，以官方命令、目录和数据实现为证。

**C，难度中。** 测试示例检索时固定示例集合、顺序、模板和总长度，严格排除验证答案。显式统计新增示例占用的上下文长度。不要把检索专用控制词追加到已绑定的本地 13K 词表。

### 73 · Jina AI Jina-ColBERT-v2

**厂商修正，核到模型、方法与通用调用路径。** [模型卡](https://huggingface.co/jinaai/jina-colbert-v2) 标注由 Jina AI 训练，列出 128、96、64 维模型及 Stanford ColBERT 等调用方式。[论文](https://arxiv.org/abs/2408.16672) 说明多语言后交互检索。第 60 项有通用训练器，仍无证据表明该训练器及其默认参数可以完整复现本行模型。本轮未核到这一版本的原训练工程。

**D，难度高。** 若单向量漏掉实体可先做二阶段细排。在相同候选集上比较逐 token 向量数、索引总字节、召回和重排增益，避免仅按单向量维度推算整库成本。

## 本地采用顺序与验证边界

1. **先验证样本质量。** 仅由训练集构造候选，建立独立人工标注集，分开原文重复、改写、相同问题多答案和数值冲突。以确定性文本规范化和哈希为参照，再比较 56、57、58、67、68 的候选召回、误判、P95 延迟和常驻内存。第 59 项的截维后归一化与任务身份作为必测边界。未经验证的相似度不直接删除样本。
2. **再验证训练信号。** 61、63、65 先核对阶段输入输出、轨迹掩码、旧策略概率、采样恢复与同一任务前后能力。66、69 的候选损失另建实验，无需改变主模型训练目标。62 和 70 涉及注意力方向或块选择，必须单列短序列、长序列和缓存测试。
3. **最后比较部署。** 60、64、71、72、73 的多向量、重排、压缩与示例检索都需要固定查询、候选和索引数据。先报告无检索基准的中文任务正确率，再报告索引构建时间、召回、重排延迟、内存、显存及生成质量。单独核查每个模型和数据的使用条件。

**本次完成度。** 以上是 18 项身份、模型卡、入口和源码边界复核。实际外部训练、权重下载、MLM 或对比学习收敛、CUDA 内核、梯度、续训、Windows 兼容、4060 Ti 与 3090 的吞吐和显存均未验证，不计为已合并优化。旧的严格重叠检查、训练目标、分词和模型权重不变。
