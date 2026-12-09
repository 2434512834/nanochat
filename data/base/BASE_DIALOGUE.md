# BASE 多轮对话统计与清洗

BASE 清洗和画像模拟默认采用 `language_policy=all`。完整对话的语言、繁体字或假名不会改变语言准入，隐私和高风险内容规则仍适用。需要旧版简体中文限制时使用 `--language-policy zh_only`，画像模拟配置写入同名字段。`zh_preferred` 与 `all` 使用相同语言准入，中文比例由语料配比控制。清洗报告记录实际策略与 SHA256，画像对比报告会标记策略是否一致。

ShareGPT 可以通过 `--source-format sharegpt` 或自动识别 `conversations`，每条消息使用 `from`、`value`，并按显式角色表转换。含未知角色或工具结果的 ShareGPT 记录需要走支持相应协议的输入路径。

支持本地 JSON、JSONL、JSONL.GZ 和对话 Parquet。除 `messages`、LCCC 和 BELLE，还能识别 WildChat 的 `conversation` 和 OASST 的嵌套 `prompt.replies`。OASST 对话级统计每树选一条路径，每个分叉优先取最小 rank，同 rank 或缺 rank 时按原始顺序，另报告整树节点数、叶子数和未纳入路径的节点数。平铺 OASST 消息需先重建树。Parquet 指纹保留普通 JSON 行的旧算法，日期、时间、二进制、Decimal 等非 JSON 原生类型使用带类型的编码。画像入口逐条读取 JSON 数组，清洗入口的 JSON 输入仍限 32 MiB。

```powershell
python -m data.base.profile_base_dialogue --source lccc=raw/lccc.jsonl --source belle=raw/belle.jsonl.gz --output-dir out/profile
python -m data.base.profile_base_dialogue --verify out/profile
python -m data.base.prepare_base_dialogue --train-input raw/train.jsonl --val-input raw/val.jsonl --output-dir out/clean --config data/base/dialogue_config.example.json
python -m data.base.prepare_pretrain_data --train-input out/clean/train.jsonl --val-input out/clean/val.jsonl --output-dir out/parquet
```

省略 `--output-dir` 时，清洗结果默认写入当前工作目录下的 `artifacts/base_dialogue/cleaned/<UTC时间>-<随机标识>/`。每次运行使用新目录，目录包含 `train.jsonl`、`val.jsonl` 和审核报告。可用 `--output-root` 或配置中的 `output_root` 修改自动生成目录的上级路径，也可用 `--output-dir` 或配置中的 `output_dir` 指定完整的新目录。命令行选项覆盖 JSON 配置中的同名设置。原始输入按只读方式处理，发布前复核输入 SHA256，已存在的输出目录会被拒绝。

画像接受重复的 `--input` 或 `--source 名称=文件`。同名来源的多文件会汇总，文件级计数和指纹仍保留。输出包括 `profile.json`、六份带筛选的 Excel、带原始位置和指纹的 `abnormal_samples.jsonl`，以及可用 `--verify` 检查的 `manifest.json`。JSONL 指纹按原始行字节计算，JSON 数组按原始元素字节计算，Parquet 使用规范化行 JSON 的指纹。跨格式比较可使用规范化对话和消息指纹。

使用 `--tokenizer-dir path/to/tokenizer --sequence-length 2048` 统计真实 Token。可用 `--tokenizer-fingerprint sha256:…` 校验指定身份。报告分别统计原始消息正文和按 BASE 角色标签渲染的文档，超窗率包含训练数据加载器添加的 BOS。渲染统计只覆盖可正常渲染的对话，并单列无法渲染的数量。未提供分词器时，Token 指标显示为 `null`。清洗入口仍使用 `--training-window` 进行复核。

画像的 SQLite 状态位于输出目录旁的 `.<输出目录名>.checkpoint`。中断后用相同输入和配置重跑即可恢复。恢复时会重读文件前缀，已提交的记录只计一次。报告在全部文件写入后整体发布，输出目录必须尚未存在。文件流无法继续读取时，报告标为 `partial`，命令返回非零状态。

`state.sqlite` 的 `record_index` 关联每条记录的原始行号或记录编号、原始指纹和规范化指纹。`file` 对应 Manifest 输入列表中的零起始索引。语言报告将文字脚本作为可复核的线索，拉丁字母比例涵盖多种语言，共用汉字的简繁状态记为未知。代码、数学、Markdown 和其他内容标签可以重叠。

### 核对 Hugging Face 下载和 split 覆盖率

```powershell
python -m data.acquisition.download_hf_dataset_full --repo-id org/dialogues --revision <commit> --output-dir raw/dialogues --pattern '^data/.*\.parquet$' --check-only --check-json download-check.json
python -m data.base.profile_base_dialogue --download-report download-check.json --download-root raw/dialogues --split 'train=data/train-*.parquet' --split 'validation=data/validation-*.parquet' --output-dir out/profile
```

将示例中的 commit、路径和分片命名替换为实际发布信息。画像记录仓库、固定版本和下载选择条件，复验已校验分片，并在 `profile.json` 的 `splits` 和来源 Excel 中列出读取、缺失、校验失败或读取不完整的分片。覆盖率的分母仅包含下载检查报告中匹配 split 规则的目标。检查时使用了索引或文件数限制，覆盖率也只代表该范围。下载报告没有上游样本总数时，样本覆盖率为 `null`。缺分片时仍生成可核查的 `partial` 报告。

全局、来源及已声明的 split 都有长度分桶。区间左闭右开，例如 `[512, 1024)`。文本质量表还按消息的空白、数字、Unicode 标点和重复行字符占比，以 10 个百分点分桶，每桶同时列消息数、字符数和 Token 数。空消息的比例记为未定义，重复行字符只累计同一消息内第二次及以后出现的相同非空行。

### 文本质量与训练统计

- **文本结构**统计行、空行、列表、规范化段落和按标点划分的句子片段。句末标点和片段长度用于分布核对，句子语义完整性需另行复核。
- **问答结构**以连续同角色消息为一块。非空用户块紧接非空助手块时计为结构上已回答，并记录两块的字符长度、长度比例和相邻轮回答重复。回答是否相关需另行复核。
- **安全统计**复用仓库扫描器，按消息记录个人信息、密钥和高风险命令的启发式命中。报告保留类别、严重度和原始定位，匹配原文和匹配片段均不写入报告。
- **局部重复**按消息统计字符 2–5 gram、Token 2–4 gram（需要 Tokenizer）、重复句子和重复段落字符。重复 n-gram 比例等于额外重复位置数除以全部位置数。相关表对消息长度和重复率的分桶计算近似 Spearman。阈值表逐项统计单个阈值将命中的消息、字符和 Token 量，多个阈值的命中可能重叠。
- **文字脚本识别**默认运行，输出汉字、拉丁字母、假名、韩文等文字证据，另列 OpenCC 简繁线索。`今天使用 CUDA 训练模型。` 会有汉字与拉丁字母两种脚本证据，主要脚本是汉字。
- **可选语言识别**用 `--language-id` 启用项目 `eval` 依赖中的 langdetect。输出消息和段落预测、置信度分桶及对话内已识别段落的语言组合。少于八个字母类字符或分数低于 0.8 记为未知。未启用时显示 `disabled`，语言结果不从脚本推断。
- **可选 Token ID 频率**用 `--tokenizer-dir path/to/tokenizer --token-frequencies` 启用。统计正文 Token ID 的整体和按角色频率、Top 100、一次出现及零出现词表项。Token 表仅输出 ID 与频次。

新增指标按全局、来源和文件汇总，有 split 时也按 split 汇总。所有统计保持只读。旧版断点需使用新的输出目录重新运行。

### 中文语料专项与正式清洗试跑

```powershell
python -m data.base.profile_base_dialogue --input raw/dialogue.jsonl --output-dir out/chinese-profile --simulate-cleaning --common-han-file reference/han.txt
```

- `--common-han-file` 可省略。参考文件为 UTF-8，内容仅含汉字和空白字符。报告记录参考文件 SHA256，按指定字表计算覆盖率。独立汉字数和单字频次始终输出。
- 专项信号包括零宽字符、私用区字符、全角和半角形式、疑似乱码及转义残留、HTML 实体、标点配对和网页提示。NFC、空白及简繁转换影响以原文与候选版本的差异位置数记录。广告、引流、截断等为保守的词面线索，合法的引用、Emoji 和中文口语也可能触发。
- 通用回复按有限词表匹配完整助手消息，并报告其消息及正文 Token 占比。已有的问答指纹另用于计算回答块频次与最高频回答占比。人工和合成比例仅使用明确的 `synthetic` 布尔声明，缺失或其他值归为未知。
- `--simulate-cleaning` 复用正式清洗器的规范化、对话渲染和精确／规范化去重规则，按画像输入顺序保留首个合格样本。报告累计每条记录的第一次拒绝原因、保留数量、语言线索和轮数变化。画像信号交叉命中另表展示。一条记录只计入一个拒绝原因。试跑不会生成训练集、验证集或清洗正文。
- 同时提供 Tokenizer 时，试跑区分拒绝记录的原始正文 Token 和保留记录的渲染 Token。无法解析或适配的记录没有估算正文 Token。保留训练 Token 另计每文档一个 BOS。窗口表给出 512、1024、2048、4096 及指定窗口的完整覆盖和单窗口超出量。实际 packing、padding 和问答跨窗口比例需要用真实训练加载器另行测量。

### 近似重复与 N-gram

```powershell
python -m data.base.profile_base_dialogue --input raw/dialogue.jsonl --output-dir out/near-profile --near-duplicates
```

近似筛查为可选项。画像以规范化对话的首条记录为代表，使用含角色与消息边界的字符 4-gram，先用 64 位 SimHash 的八分带索引找候选，再核对汉明距离和哈希后的 4-gram Jaccard。默认至少 12 个不同片段、汉明距离最多 7、Jaccard 至少 0.80。报告给出候选比较数、确认对数、命中代表数、来源组合和最多 100 对可定位示例。每个代表默认最多比较 500 个候选，触及上限且有剩余候选时报告 `candidate_limit_reached`。该方法针对词面相似，报告中的近似对不参与清洗或自动合并。

字符 2–5 gram 与 Token 2–4 gram 的消息级重复率分桶继续保留，并增加按消息分别累计的全部位置数、额外重复位置数和可计算的消息数。由这些总量计算加权重复率。字符统计使用 NFC 与空白规范化，Token 统计需要加载正式 Tokenizer。近似筛查中的跨对话 Jaccard 与这里的消息内重复率是两个指标。

### 前置语义抽样与评分验收

```powershell
python -m data.base.profile_base_dialogue --input raw/dialogue.jsonl --output-dir out/semantic-profile --semantic-sample-per-stratum 20 --semantic-sample-seed 42
python -m data.base.semantic_dialogue_audit --sample out/semantic-profile/semantic_sample.json --verdicts reviewer-a=offline/a.jsonl --verdicts reviewer-b=offline/b.jsonl --min-reviews 2 --min-agreement 0.8 --output out/semantic-score.json
```

每层按来源、split、文字脚本、完整问答轮数区间和正文字符长度区间分组，用固定种子的哈希顺序抽样。同一输入和配置可重现同一批记录，报告说明每层总体记录数和抽取数。样本包只包含样本 ID、原始位置、文件及记录指纹、分层信息和评分说明。审核人员在确认文件 SHA256 后，按行号或记录编号查看原始对话。

每位审核人单独提供 JSONL，每行使用样本包中的 `sample_id`，并将样本包的 `report_fingerprint` 填入 `sample_fingerprint`。同一样本在同一审核文件中只能出现一次。以下是字段示例：

```json
{"sample_id":"sha256:样本ID","sample_fingerprint":"sha256:样本包指纹","checks":{"coherence":"pass","relevance":"flag","entity_consistency":"uncertain"}}
```

判定取值为 `pass`、`flag` 或 `uncertain`。无法从对话判断时记为 `uncertain`，漏填单项计作未评。报告按层和检查项列出通过、标记、不确定、争议及缺评，并报告审核人配对的一致率和 Cohen's kappa。验收默认要求每层每项覆盖 100%，可通过 `--min-coverage` 修改。覆盖率或指定的一致率门槛不满足时仍写报告，命令返回非零状态。验收针对审核覆盖和一致性，结果用于抽样复核，没有自动过滤动作。样本得分的分母是抽样记录。

正式清洗器的 `--semantic-audit` 继续接收清洗后 `dialogue_id` 对应的审核记录，前置样本 ID 使用原始记录定位。

### 额外验收入口

```powershell
python -m data.base.profile_base_dialogue --split-input train=raw/train.jsonl --split-input validation=raw/validation.jsonl --benchmark-jsonl eval/reference.jsonl --output-dir out/audit
python -m data.base.dialogue_language_evaluation --gold eval/language-gold.jsonl --confidence 0.8 --min-letters 8 --output out/language-eval.json
python -m data.base.measure_dialogue_packing --parquet train/shard_00000.parquet --tokenizer-dir path/to/tokenizer --batches 16 --output out/packing.json
```

- 跨 split 报告统计精确、规范化、消息、段落和问题重叠。显式传入 Benchmark JSONL（每行一个 `text` 和可选 `id`）后，复用数据目录的精确、规范化和字符 N-gram 包含筛查。命中按消息对比参考文本，并按对话归并，不代表已证实评测污染。
- 画像可用 `--language-confidence` 和 `--language-min-letters` 调整语言识别门槛。消息与对话的多语言组合按通过识别门槛的段落字符占比计算，`--language-mix-min-share` 默认 0.15，分母包括未知段落。独立语言评估接收人工提供的 `text`、`language` 金标，报告 Accuracy、逐类 Precision／Recall／F1、宏 F1 和混淆矩阵。脚本、内容类型、语言预测继续分开。
- `--simulation-policy` 接收 JSON，支持 `ignore_text_rules`、`min_complete_turns`、`require_han`、`exact_dedup`、`normalized_dedup` 和 `review_sample_seed`。例如可将 `traditional_or_mixed_chinese` 加入 `ignore_text_rules` 做反事实试跑。可独立评估的正式规则另有交叉表，重复命中基于当前策略已保留的先前记录。每种拒绝原因按种子哈希抽最多十条复核定位。传入 `--compare-cleaning-report` 可对照同一批输入的正式报告，新的正式报告带输入 SHA256，相同 Tokenizer 时还比较原始正文和保留渲染 Token 总量。
- 语义评分可附每项 1–5 分的 `scores`、审核人的模型和提示版本（`--reviewer-metadata`），以及相同样本包的人工金标 JSONL（`--gold`）。金标报告覆盖评出的标签和缺少预测的金标数量。文字 IP 和带地址标签的匹配属于安全提示，报告仅输出标签。
- `--source-metadata` 接收以来源名为键的 JSON，可声明 `license`、`url`、`revision`、`usage_terms`、`published_at`、`collected_at`，以及 `split_records` 上游行数。分片覆盖率与基于声明的记录覆盖率分别列出。声明随报告保存，方便审核。
- `--chinese-lexicon` 接收 UTF-8 TSV，第一列为汉字词语，第二列可选类别。报告按最长不重叠词匹配统计词频、成语或口语等用户定义类别，反映字典覆盖范围。`--han-growth` 按实际输入顺序记录汉字覆盖增长。Tokenizer 对照报告另列每个 Unicode 码点一个 Token 的基线。
- Packing 命令通过实际 BASE loader 读取已发布的文本 Parquet。每个 `--parquet` 可配一个 `--weight`。输出裁剪、额外 BOS、掩码目标和有效目标，统计范围是指定批次。文本 Parquet 缺少问答边界，跨窗问答仍需结构化输入。

输入中的消息角色、正文及代码布局用于清洗和去重。OpenCC 和文字脚本提供语言线索，共用汉字以及只有汉字的日文无法可靠区分。语言门禁跳过常见 Markdown 代码区域，保留技术术语。个人信息匹配由现有安全扫描器处理，命中样本的拒绝记录只含来源、指纹及原因。

离线语义审核可用 `--semantic-audit verdicts.jsonl` 导入。每行格式如下，`dialogue_id` 使用已清洗样本中的 ID。各检查取值为 `pass`、`flag`、`uncertain`，后两者列入 `review.jsonl`。审核记录通过来源和 ID 回查。判定由外部离线模型或人工提供。

```json
{"dialogue_id":"sha256:已清洗样本的指纹","checks":{"coherence":"pass","relevance":"uncertain","entity_consistency":"flag"}}
```

## 语言构成

在 WSL 中从仓库根目录运行。

```bash
uv sync --extra eval
uv run --no-sync python -m data.base.profile_base_dialogue \
  --split-input train=raw/train.jsonl \
  --split-input validation=raw/validation.jsonl \
  --language-id --language-confidence 0.8 --language-min-letters 8 \
  --language-mix-min-share 0.15 --output-dir out/base-language-mix-v11
uv run --no-sync python -m data.base.profile_base_dialogue --verify out/base-language-mix-v11
```

语言构成使用每条对话已有的 `dialogue_script` 值作为定位信息。每种成分的占比等于包含该成分的有效消息数除以有效消息总数。有效消息是角色为 `user` 或 `assistant`、正文为非空白字符串的消息。纯数字、公式、代码、URL、符号和 Emoji 等有效正文计入分母。角色统计使用各角色自己的有效消息数，`system` 单独统计。逐对话的 `total_messages`、`user_messages` 和 `assistant_messages` 为适配后的原始计数。零分母时占比在 JSON 为 `null`，在 Excel 留空。

| 字段前缀 | 消息计数条件 |
| --- | --- |
| `simplified_chinese`、`traditional_chinese` | 中文片段具有对应的 OpenCC 用字证据 |
| `mixed_chinese_script` | 同一条消息同时具有简体和繁体证据，也计入两种用字 |
| `unknown_chinese_script` | 有独立汉字片段，但缺少可靠中文措辞或简繁用字证据，例如「山」「東京都」 |
| `english`、`japanese`、`korean` | 独立的英文、日文或韩文证据。假名和 Hangul 可提供直接证据 |
| `other_language` | 至少识别出一种其他语言。具体代码单独计数 |
| `multilingual` | 至少两种语言各自达到片段字母占比门槛。简繁用字同属中文 |
| `unknown_language` | 正文保留可读文字，整条消息缺少可靠的语言证据 |
| `no_natural_language` | 排除已识别的代码、公式和 URL 后，正文没有自然语言文字证据 |

每个前缀包含 `_count` 和 `_ratio`。同一条消息可覆盖多列，各列占比之和允许超过 100%。总体、来源、split 和文件汇总先合并消息数，再计算占比。判定多语言混合时，至少两种语言各自达到片段字母占比门槛。未识别片段及技术词的字母仍计入这个门槛的分母。

语言构成识别使用 NFKC 副本。它从正文中排除常见的围栏代码、行内 Shell 命令、函数调用、SQL、公式、URL 和标记。对汉字片段先检查中文措辞，或使用 OpenCC 判断简体字形是否与其日本新字体不同，再使用原 OpenCC 证据判定简繁。假名和 Hangul 提供直接证据。开启 `--language-id` 后，离线词汇规则优先处理具有多个特征词的短片段，其他片段使用符合文字脚本的 langdetect 结果。最小字母数同时约束词汇和 langdetect，置信度阈值约束 langdetect。共享汉字、无分隔的同脚本换语、专名、无围栏代码及复杂公式仍有歧义。

关闭 `--language-id` 时，英文、其他语言、其他语言代码、多语言混合和未知语言字段为空。OpenCC、假名、Hangul 和无自然语言证据继续运行。

`language_distribution.xlsx` 新增四张工作表。

- `Dialogue Language Mix` 按对话列出源文件定位、原主标签、有效消息分母、各成分计数、占比和其他语言代码。达到 Excel 行数上限时继续在后续工作表写入。
- `Language Mix Summary` 按全局、来源、split 和文件汇总。
- `Language Mix by Role` 为各汇总范围列出 `user`、`assistant` 和单独的 `system`。
- `Other Language Codes` 列出其他语言的代码、名称、消息数和覆盖率。

`profile.json` 的 `dataset`、来源 `metrics`、split `metrics`、文件 `metrics` 各含 `language_composition`，其中也包含 `by_role` 与 `other_language_codes`。顶层 `language_composition_settings` 记录算法版本 `nanochat.base_language_composition.v2`、检测副本的规范化方式、识别器和 OpenCC 版本、种子、阈值与分母定义。v11 将算法版本纳入断点签名，逐对话结果和进度仍同批入库。v10 或更早的断点需要使用新的输出目录重新扫描。重新扫描会生成新的画像快照，语义抽样的样本 ID 和抽中记录可能随快照变化。

## 报告示例

以下是示意片段，未使用真实语料运行。

清洗前的 `profile.json` 包括全局 `dataset`、逐来源 `sources` 和全局 `duplication`。下例节选了记录、对话和消息计数，以及混合文字脚本的比例。

从画像 v5 开始，原 `*_language_distribution` 脚本字段改名为 `*_script_distribution`，主要和辅助脚本字段也使用 `*_script_*` 命名。语言识别结果仍使用 `*_detected_languages` 字段，Excel 分别列在 `Script Detection` 和 `Language Identification` 工作表。旧断点需使用新输出目录重新生成。

```json
{"dataset":{"counts":{"records":4,"dialogues":4,"messages":16},"message_script_distribution":{"han_latin_mixed":{"count":11,"ratio":0.6875}},"language_identification":{"status":"disabled"},"dialogue_rendered_tokens":null}}
```

清洗后的 `cleaning_report.json` 示例。

```json
{"schema":"nanochat.base_dialogue.v3","counts":{"input":4,"train":1,"val":1,"normalized_duplicate":1,"personal_information":1}}
```

目录还包含前后对照的 `language_distribution.json`、`quality_distribution.json`、`duplicate_report.json` 和 `split_leakage_report.json`。划分检查覆盖完全重复、规范化重复和首问分组。近似聚类、语义模型验收和性能基准仍需单独完成。
