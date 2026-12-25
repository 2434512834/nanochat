# 语料清洗与分类验收

## 执行前记录

- 用户限定只同步到云端。main HEAD、本地 origin/main 均 ce3656fa8eedbbd4c56006c91279eadbd35d64ea。原工作区已有训练、评测、审计等多处修改及未跟踪文件，清单和相关审计文档索引在 outputs/corpus-bdzPfZ-{status.txt,reference.json}。不推送，不更改默认训练或评测集。
- WSL 列表返回帮助，按授权使用云端 Ubuntu，CPU 工作，A800 80GB 不启动训练。历史 /root/nanochat-opt-42f6db6 无 .git，tasks/lccc.py 与本地哈希不同。在 /root/nanochat-corpus.bdzPfZ/current 独立副本核对 tasks/lccc.py、data/parquet/quality.py、nanochat/dataset.py 与本机一致。数据写入 /hy-tmp/nanochat-corpus.bdzPfZ，开始可用约 84 GiB。
- 调用链为 data/parquet/convert_to_parquet.py → data/parquet/quality.verify_manifest → 独立离线清洗分类 → nanochat.dataset.get_parquet_paths 与 tasks.lccc.LCCC → SFT 对话渲染。原数据 domain 按整库指定，精确去重使用 NFC 与换行，未覆盖 LCCC 分词空白差异。旧报告记录跨集压平重合，需要独立复查。JSONL 专项数据由独立白名单归档，评测、辅助索引与训练分开。
- P0 防泄漏，P1 保持样本、完整问答、大小写、缩进、角色和来源。只以归一化键判定隔离，不改原文。按完整对数、语言和主题多维标注。疑似冲突不裁决，隔离记录可回查。风险包括泛化问题产生误隔离、关键词误标、内存与磁盘消耗、输出混入原目录。目标为分批处理、原子新目录发布、内容与数量校验、注错和真实全量跨集回扫、真实读取及专项入口测试。回滚只需停用新目录。

## 最终交付

仅使用云端 /hy-tmp/nanochat-corpus.bdzPfZ/v3/。inventory.csv 列出 66 个非空分类、用途、拆分和相对路径。云端代码目录 /root/nanochat-corpus.bdzPfZ/current。上级目录的第一轮与 v2 为审计对照，禁止拼接重复使用。原始数据、默认配置和历史评测没有修改。

| 入口 | 用途 |
|---|---|
| dialogues/accepted/ | BASE 和 LCCC 格式的 SFT 可读取这一路径，含独立清单。下设 train、val、test。 |
| dialogues/accepted/train/zh_multi_turn/ | 中文多轮，至少两个完整问答对 |
| dialogues/accepted/train/zh_single_turn/ | 中文单轮，一个完整问答对 |
| dialogues/quarantine/ | 隔离副本，保留 reason、hits、来源、原文。仅供核查。 |
| specialists/ | 按用途、主题、拆分存放 JSONL。各任务协议不同，不能把此目录直接交给 LCCC 加载器。 |
| specialists/catalog.jsonl | 每条专项记录的来源行号、目标文件、行号及分类 |
| specialists/project/code/ 与 specialists/continual/code/ | 分别为工具交互项目修复与编程短问答 |
| specialists/cold/math/ 与 specialists/formal/math/ | 分别为冷启动算术推理与可验证数学问答 |

### 真实清洗与分类结果

输入为已有 71 个 Parquet 分片，不重复扣除上游已删除的 1,063 条。新视图保持原始 text、turns、sample_id、domain、大小写和代码缩进。按对话边界与完整问答对数分类，3 句中的第 3 句留在原记录，SFT 不把无答尾句当作监督。跨集合用 NFKC 去空白且保留大小写的比较键。逐项对照整段正文、逐轮内容、完整 SFT 对话、截至每个已配对用户提问的全部历史。保护顺序 test → val → train，原验证、测试源文件始终保留。训练集内部去重按原话轮序列和 NFC、换行规范化处理，在非代码单行中文中也比较去汉字间空格后的序列，保留同题不同答。仅隔离，不裁决真伪。

| 拆分 | 原始行 | 收录 | 隔离 | 中文单轮 | 中文多轮 |
|---|---:|---:|---:|---:|---:|
| train | 6,819,450 | 6,443,344 | 376,106 | 4,973,799 | 1,467,650 |
| val | 19,996 | 19,441 | 555 | 15,666 | 3,769 |
| test | 9,997 | 9,997 | 0 | 7,900 | 2,096 |

- 共收录 6,472,782，隔离 376,661。训练集含混合语种单轮 1,099、多轮 792、英文多轮 1、语种待定单轮 3。训练隔离原因分别为跨集重合 375,977、训练会话重复 106、疑似联系方式广告 23。验证隔离的 555 条与测试集重合。命中可包含通用问候与合理多解，隔离量不能解释为脏数据量。清洗后验证集不可替代旧验证集做同口径对比。
- 复算训练池原有的规范化完整正文命中验证样本 11,576 条、测试样本 5,434 条。逐轮边界命中分别为 11,576、5,433。独立全量扫描最终 219 个收录分片，跨集正文、完整 SFT 会话和提问上下文命中均为 0。另对专项提示与对话各用户句跨来源比对，训练对留出命中 0。范围不含语义近重复、外部评测污染或真实答案冲突裁决。未将 LongBench 评测资料当训练语料。
- 专项来自 26 个文件，共 1,266 行，train 604、validation 278、dev 128、calibration 128、test 128。按全量 / train 列出数学 535 / 331、代码 70 / 36、逻辑 207 / 67、科学 200 / 64、证据问答 201 / 65、中文语言 5 / 3、信息提取 4 / 3、文本转换 4 / 3、混合索引 40 / 32。32 条训练索引不是额外独立问答。36 条代码训练记录含 32 条项目修复、2 条教程式短问答、2 条教师示例，规模不足以证明通用编程能力。分类优先采用有校验的来源声明。教师及自然文本的语言、主题为规则判断，未经全量人工标注，不报告准确率。

### 修改、复现和验证

- data/corpus_tags.py 与 scripts/clean_dialogues.py 负责打标、原子发布和新视图清单。首版将讨论 Java 职业的闲聊误路由到代码类，现固定按语言及轮次路由 LCCC，主题仅记为 candidate 标签。英文短指令 translate into 原先漏标，已修复。scripts/catalog_specialists.py 独立归档专项，scripts/check_clean_dialogues.py、scripts/corpus_inventory.py 独立回扫并制表。严格加载所需的 manifest、质量报告和分片 SHA256 已补齐。
- tests/test_clean_dialogues.py、test_catalog_specialists.py、test_check_clean_dialogues.py、test_corpus_inventory.py 共 48 项通过。额外 data/tests 和对话协议、SFT、曝光、边界等回归 127 通过、5 跳过，其中 4 项需 CUDA、1 项需 xlwt。前一轮短翻译测试的失败保存在 unit2.log。没有合计重复测试。SFT 入口另抽取 512 条，监督目标 14,731 个，错误 0。按三集合中文单轮、多轮分层检查 1,344 条，原始话轮、角色、结束标记与有效监督均通过。实际使用云端已有 32,768 词表的分词器，未替换。BASE 每个 train、val 抽查 512 条，往返一致，严格加载通过，未执行训练更新。
- 九类风险中，数据/分词器、生成边界、样本完整性和训练监督由全量清单、隔离回扫与渲染验证覆盖。CUDA 生命周期、浮点优化器、KV、训练续跑、多卡归约及训练性能路径未改，未据此验收 GPU、D32 或宣称质量或吞吐改善。工作期间其他修改将本地 HEAD 推进到 cd653c8，云端以隔离基线加本次 9 个代码和测试文件验证，与本地对应文件 SHA256 一致。本次未提交或推送。
- 新版本必须使用另外一个空输出路径。L 指向原始 LCCC 转换目录，OUT 指向新输出根。按下列顺序执行。

```bash
python -m scripts.clean_dialogues "$L" "$OUT/dialogues" --workers 10
python -m scripts.catalog_specialists --root . --output "$OUT/specialists"
python -m scripts.check_clean_dialogues "$OUT/dialogues" --workers 9
python -m scripts.corpus_inventory "$OUT" --workers 5
python -m scripts.pretraining_audit --dataset "$OUT/dialogues/accepted" --tokenizer /hy-tmp/lccc-bpe/tokenizer --context 2048 --sample-size 512 --output "$OUT/pretrain.json"
NANOCHAT_BASE_DIR=/hy-tmp/lccc-bpe python -m scripts.audit_supervision lccc "$OUT/dialogues/accepted" "$OUT/sft.jsonl" --limit 512
```

最终状态 **PASS WITH LIMITATIONS**。本轮仅清洗分类与离线验收。云端 v3 约 1.8 GiB，数据盘余量约 79 GiB。输入 manifest SHA256 为 881a522cad9a8447d47b6cede2458e536a4e48bfda98f89109a7718909afd1e4，收录视图 manifest 为 565056c04515799e1012ffaf318719bfd5461e851cfc6bf1cc2d1399cb501bc1，专项 manifest 为 ea2f7f4699ec33f4accedc82e51b611c88b76a2671afa37b1d7185759b835409，目录 CSV 为 ab1639bb9f9f300da9a56fcea48737afbab584597e0a4f00dab8d6106683442d。
