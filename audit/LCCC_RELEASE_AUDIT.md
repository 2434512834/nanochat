# LCCC-base 发布门禁现状审计

工作基线为 `8ddf874`。现有[验收报告](INTEGRATED_ACCEPTANCE.md)的 206 组跨集合问题和 153 组监督冲突来自全量 valid/test 与 32 条 train。全量原始文件的既有只读统计是 6,850,506 条，见[全量原始审计](text-corpus-final/FINAL_REPORT.md)。后者只证明原始完整对话的精确统计。

- [_inspect](../data/sft/audit_dialogue_corpus.py) 消费调用方提供的文件，没有内置抽样上限。现有正式流程不能证明传入的是约定的完整三分区。本批为全量入口显式给定三份原始文件和记录总量，保留文件、记录位置、错误和关闭式门禁。
- [_diagnose](../data/sft/audit_dialogue_corpus.py) 已按每轮完整前缀检测监督泄漏与异答。原报告没有交集、轮次和单轮多轮交叉的专门统计。首问指纹只能用于候选分析。
- 旧清洗预览只建议整条训练等价重复的修复。正式 `apply` 仍要求上游审计通过。本批保留该接口，新增隔离后的候选重建路径与独立复查，原始文件只读。
- [LocalSFT](../tasks/local_sft.py)加载整条对话并走[共享标准化](../nanochat/post_training/sft_records.py)。清洗应隔离整条受影响记录，保留未受影响对话的历史和角色顺序。
- 近似候选只用于复核。评测集异答需要人工裁决。候选重建目录与正式发布状态分开记录。
