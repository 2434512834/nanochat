# 离线语料登记、审阅与中文 BASE 接入

本轮状态为 `IMPLEMENTED_UNVERIFIED`。只开发，以下接口均未运行。没有读取实际语料、生成数据、检测设备或连接云端。文中命令只供后续另行安排的 WSL Linux 阶段使用。

## 基线和改动前分析

本地 main 与本地跟踪引用为 cd653c8，已有清洗、Agent、训练管理及其他未提交开发。声明依赖 Python ≥3.10、PyArrow ≥21、Torch 2.9.1，JSON 数组依赖项目 data 可选项 ijson。没有探测安装环境。清洗报告及 CSV 提供分类、来源用途、拆分、记录数、相对路径，未提供逐源许可或可在本机读取的远端分片。现有 training_ops.quality 已有按文件审计、规则和 SQLite 近重复索引，但缺少同源视图绑定、逐条分级、按质量选择代表及跨阶段对照。训练样本不足、模型效果属于待研究问题。

本次限定新增 nanochat/corpus 中的 registry、documents、scoring、review 和包入口、scripts/corpus_assets.py、三份 runs 配置、tests/test_corpus_assets.py 和本文。调用链为离线 CLI → Registry → data.dataset_reader → 文档适配或 quality_rules/QualityIndex → 独立旁表 → 可选 convert_datasets → 既有 BASE、CPT 入口。原始训练代码、Agent 环境、分词器、CUDA 和模型路径不变。

P0 风险为训练/留出污染、源发生变化、非法输入、半成品误发布。P1 风险为近似召回遗漏、合理重复误隔离、长文窗口重复计数及 SQLite 磁盘压力。预定在 WSL 测试非法输入、派生链、同题异答、跨阶段和 Agent 反事实、候选上限、完整性、并发与中断，再做真实 BASE、CPT、分片读取、数值/更新/恢复及吞吐回归。此轮均未执行。

## 注册

`python -m scripts.corpus_assets register --config runs/corpus_registry.json --output <新目录>`

- 配置的 inventory 可省略。默认 path、sha256 引用清洗报告的五列 CSV 和报告所载摘要，未在本轮重新计算。root 为 null 只登记清单，状态写在 summary.unbound，文件摘要保持 null。后续将 root 指向已获授权的本地 v3 副本。不会访问 source_url。prefix 和 dataset_version 标记来源身份。LCCC 归入 sft，专项按原始用途区分，index 单独保留。发布前按真实文件重新绑定。
- sources 是本机文件或同格式分片目录的列表。每项至少给 dataset_id、source_path、training_stage、split。也接受既有的 source_id、path、stage、task 别名。路径相对工作目录。split 支持 train、dev、validation（val、valid）、test、ood、sealed_test、calibration。只有 train 能进入 training_sources，index 等辅助材料不能作为训练阶段。跨集合相同文件字节、父子分区不一致、行级 split 冲突均拒绝。
- training_stage 支持 base、cpt、mid、sft、specialist_sft、preference、dpo、kd、rlvr、agent_trajectory、agent_environment、agent_sft、agent_bc、agent_kd、agent_dpo、agent_rlvr、alignment，以及 index、calibration、validation、test。若要保留 BASE 视图，三分区均指明 base，由 split 独立保护。
- dataset_name 默认 dataset_id，dataset_version、license、language、quality_level、origin 未知时记 UNKNOWN。domain 默认 general，task_family 默认 domain。source_type 从实际文件/目录推断，未绑定清单为 inventory。source_url、difficulty、record_count、token_count、supervised_token_count、parent_dataset、created_at 未知时留空，schema_version 默认 1，processing_version 默认 corpus-assets-v1。created_at 表示来源创建时间，登记时间在顶层 manifest。来源和许可由使用者提供，不能据此证明真实性。长期生产应钉住 sha256，文件为字节摘要，目录为排序后的相对路径与文件摘要列表的规范 JSON 摘要。
- format 默认 auto，支持 JSON、JSONL、TXT、CSV、Parquet，reader 传给现有读取器。BASE/CPT 的 TXT 默认一份文件一篇，其他默认一行一条。目录请只放同一拆分的目标分片。无头 .bin 显式给 reader.dtype（uint16、uint32、int32）、byteorder（默认 little）和可选 vocab_size，按宽度登记 token_count。Registry.token_blocks 分块读取。模型权重、索引和任意自定义缓存不能当作 Token 流。二进制源按独立配置登记，文本审阅使用其原文。登记文件只绑定路径、摘要与已声明元数据。审阅或导入时才读取行、核对记录数。
- views 在已登记项上按序产生同路径视图，每项给 parent_dataset、dataset_id、training_stage，可改 task_family 和 dataset_name。已物化派生文件用 sources 的 parent_dataset 引用先登记的同分区源。提供稳定行级 document_id、group_id、problem_id、source_sample_id、parent_id 等标识，缺少这些信息时无法仅凭语义反推出完整来源链。
- Registry.from_manifest(path) 重绑已发布 register/review 的源文件摘要。Registry.training_sources(stage) 返回现有 training_ops 格式的逐文件训练候选，调用者仍需按 reader、业务协议和 decisions 做准入，不能据此直接认为每一行都可训练。

## 质量与去重

`python -m scripts.corpus_assets review --config <本地登记配置> --quality runs/corpus_quality.json --output <审阅新目录>`

- 复用 training_ops 的 content、signals、configuration、QualityIndex 与数据集读取器。非法解码、非法 JSON、记录数错配、源变化、超出候选上限或临时数据库完整性异常会阻止发布。全部留出先于 train 登记。输出在同文件系统临时目录中构建，锁住目标，最终重命名，禁止覆盖。同等输入可能需要大量暂存和索引空间。
- quality.jsonl 的 ordinal 从 1 起。dataset_id、绝对 file、file_sha256、position、record_sha256 定位原始记录，JSONL 的 position 为从 1 起的物理行号。sample_id 首选声明值或 Agent 元数据，无则用文件摘要和位置生成。支持 Agent 的 environment_sha256、trajectory_sha256、group_id、parent_id，不从参考动作反推可用工具。与 decisions.jsonl 顺序一一对应。
- scoring.ngram 控制逐条重复率窗口。scoring.rules 复用 training_ops 阈值，其内 rules 对应原 Parquet 阈值。dimensions 给出结构、汉字、有效内容、连续字符/句子/n-gram 重复、异常符号、标点、乱码、短填充、广告、模板痕迹、字符多样性、角色、缺答、疑似截断和重复回答等信号。字符多样性仅是信息密度代理。qa_relevance、reply_completeness、context_continuity、factual_consistency 默认为 UNKNOWN。可在本地通过 review(..., local_scorer=回调) 及 scoring.local_model 标示版本，回调接收 text、pairs 并返回这些语义分项的 [0,1] 数值。不加载远端评分服务。
- weights 只纳入列出的维度。正向项按 1 减观测值，负向项按观测值计算扣分，去掉 UNKNOWN 后归一化，quality_score 为 1 减总扣分。结构异常直接为 E。penalties、quality_reasons 分别记录分项扣分和问题。buckets 为 A/B/C/D/E 的降序下界，A 高、B 常规、C 低、D 待审、E 排除。默认规则仅为待校准示例，不能判定事实正确。
- matches.jsonl 用 first、second 关联 ordinal。严格键包括原文、规范化、问题、问答、场景、文档和问题 ID 等。模板、操作、操作数、局部片段和改写相似是候选。同一问题不同回答单列，可能来自合理的多解或隐藏环境。跨阶段用 across_stages 标明。每个身份仅保存每个分区的一位见证者，不枚举重复簇内每一对。
- leakage.near_method 可选 lsh、prefix、off，对全文、提问、长段落与话轮共享磁盘索引，min_chars 限制局部片段。相似度采用现有字符 5-gram Jaccard 与 near_threshold。默认 MinHash 分带为近似召回。semantic_model 非空时需声明相同 embedding_model 的本地向量或向 review 传 embedding(text) 回调，按高幅值带符号坐标的分带召回后以余弦及 semantic_threshold 判断。max_candidates 分别限制现有字符候选与向量候选。不能保证找到所有语义改写，尤其短问句和不同数字表达。
- decisions.jsonl 记录 decision、reason、cluster、representative。留出固定 holdout，严格跨分区命中的训练记录隔离。近似跨分区匹配默认 review，可设 quarantine_near=true 隔离。retention=quality 按训练阶段与 NFC/换行规范化全文、环境、偏好分支选最高分，平手先到者优先。first 取最早可用项，all 保留所有满足条件者。同分区仅近似重复不删除。审核索引是旁表，不包含可直接作为模型输入的隐藏答案或原文。

## 中文 BASE、CPT 接入

示例登记配置中的相对路径需替换为真实授权数据。只使用本地路径，每个源有独立分区。

```json
{
  "sources": [
    {"dataset_id":"book-train","training_stage":"base","split":"train","domain":"textbook","source_path":"local/train.jsonl"},
    {"dataset_id":"book-val","training_stage":"base","split":"validation","domain":"textbook","source_path":"local/val.jsonl"},
    {"dataset_id":"book-test","training_stage":"base","split":"test","domain":"textbook","source_path":"local/test.jsonl"}
  ],
  "views": [
    {"dataset_id":"book-cpt","parent_dataset":"book-train","training_stage":"cpt"}
  ]
}
```

- `documents --config <登记配置> --dataset-id book-train --documents runs/base_corpus.json --output <新目录>` 输出 documents.jsonl。支持 text、body、paragraphs，保留 title、完整 body、段落、来源和原始 metadata。字段映射 fields 支持 title、body、paragraphs、document_id、metadata。非标准正文字段优先在来源 reader.text_field 统一指定，确保审阅、BASE 和导入使用同一正文。domains 列出百科、知识、科普、说明文、新闻、技术、教材、问答、故事、生活、数学、代码说明、事实、双语和长文，可按本地领域扩展。导入本身不自动过滤，训练应优先使用下述已审阅视图。
- 默认 window_tokens=null 只写全文。另配 tokenizer.path、tokenizer.sha256 与窗口大小才会加载本地快照并附加 windows.jsonl。0 ≤ overlap_tokens < window_tokens，context_tokens 是重复上下文的长度。整篇编码后窗口切分，重叠部分不能重复监督。eos=document 用既有文档边界，null 关闭，也可给已有特殊 Token 名称。只有原文末尾加一次，不新增词表项。训练沿用原加载器，窗口旁表供其他显式消费者使用。
- `base --config <登记配置> --review-dir <审阅目录> --train book-train --validation book-val --test book-test --output <发布新目录>` 绑定同一份审阅清单、文件、位置、文档和正文指纹。要求同领域三份独立且非空的 base/cpt 视图，禁止重分配留出集。只有训练 keep 及原始 holdout 保留，复用 data.parquet.convert_to_parquet.convert_datasets 生成原生清单与 Parquet。BASE 使用 `--dataset-path <发布目录>/base`。CPT 的 `--train` 与 `--validation` 分别使用 `<发布目录>/documents/train.jsonl` 和 `val.jsonl`，均沿用原分词、打包、监督与恢复契约。test 保留给独立评测。
- 每条子命令前置 `python -m scripts.corpus_assets`。无自动启动或默认训练配方替换。审批、授权、实测召回、性能与端到端结果均待后续独立处理。
