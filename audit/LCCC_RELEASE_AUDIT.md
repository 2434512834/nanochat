# LCCC-base 发布门禁现状审计

工作基线为 `8ddf874`。现有[验收报告](INTEGRATED_ACCEPTANCE.md)的 206 组跨集合问题和 153 组监督冲突来自全量 valid/test 与 32 条 train。全量原始文件的既有只读统计是 6,850,506 条，见[全量原始审计](text-corpus-final/FINAL_REPORT.md)。后者只证明原始完整对话的精确统计。

- [_inspect](../data/sft/audit_dialogue_corpus.py) 消费调用方提供的文件，没有内置抽样上限。现有正式流程不能证明传入的是约定的完整三分区。本批为全量入口显式给定三份原始文件和记录总量，保留文件、记录位置、错误和关闭式门禁。
- [_diagnose](../data/sft/audit_dialogue_corpus.py) 已按每轮完整前缀检测监督泄漏与异答。原报告没有交集、轮次和单轮多轮交叉的专门统计。首问指纹只能用于候选分析。
- 旧清洗预览只建议整条训练等价重复的修复。正式 `apply` 仍要求上游审计通过。本批保留该接口，新增隔离后的候选重建路径与独立复查，原始文件只读。
- [LocalSFT](../tasks/local_sft.py)加载整条对话并走[共享标准化](../nanochat/post_training/sft_records.py)。清洗应隔离整条受影响记录，保留未受影响对话的历史和角色顺序。
- 近似候选只用于复核。评测集异答需要人工裁决。候选重建目录与正式发布状态分开记录。

## 跨集合误删修复

原始审计继续统计所有已识别的监督重叠。候选清洗先处理无效记录和监督冲突，再依次处理 Valid、Train。每次隔离低优先级记录前，都要确认更高优先级仍有可发布且未被隔离的同一监督目标。被安全检查拦截的 Test 样本和已经隔离的 Valid 样本均不参与删除判定。

云端旧版复现两项误删，新版定向用例共通过 18 项。使用 32 条 LCCC-base Train、完整 20,000 条 Valid 和 10,000 条 Test 重建了独立候选，再全量复扫该候选。复查中跨集合相同监督样本为 0，仍有 169 组受保护的 Valid/Test 异答上下文。Manifest 和 LocalSFT 抽样读取通过。正式发布仍为 BLOCKED，全量 Train、中文近似重复和人工裁决未纳入此次修复验证。

云端证据位于 /hy-tmp/lccc-retained-dedup.InfrB4XU/，包括 old-tests.log、fixed-tests.log、rebuild.log、verify.log 及独立候选目录。原始文件保持只读。

## 多轮监督完整覆盖

自动隔离要求一条最终留存的对话覆盖待移除记录的全部监督目标，并使用相同的截断策略。跨集合部分重叠保留完整对话，另写入 `repair/partial_overlap_review.jsonl`，记录来源、原始位置、指纹、完整 payload、监督目标和匹配证据。

云端旧版针对新增场景出现 4 个失败，修复版定向测试 19 项通过。使用 32 条 Train、完整 20,000 条 Valid 和 10,000 条 Test 重建并复扫候选。3 条 Valid 多轮记录各有 2 个监督目标，仅 1 个与高优先级集合重叠，均完整保留并进入复核。跨集合完整对话重复为 0，另有 169 组 Valid/Test 异答，发布维持 `BLOCKED`。

云端证据位于 `/hy-tmp/lccc-whole-coverage-validation/`。全量 Train 和生产 Token 级等价性尚未验收。

## 人工裁决与候选重建

`python -m data.sft.dialogue_adjudication export --candidate-dir <候选目录> --output-dir <审核目录>` 导出隐去集合标签的 `review.jsonl`、用于决策归属的 `private_index.jsonl` 和汇总。每个案例绑定候选 Manifest SHA256、问题类型及成员的原始位置与指纹。给首轮审核者提供 `review.jsonl` 即可。

审批行使用 `nanochat.dialogue_adjudication.v1`，填写 `case_id`、`candidate_manifest_sha256`、`decision`、`reviewer`、`reason` 和 `review_status: approved`。异答可用 `keep_test_only` 或 `keep_valid_only` 并附 `option_id`，也可用 `exclude_group`。部分重叠可用 `quarantine`，Valid 可用 `derive_valid` 并附 `derived_record` 和 `recovery_evidence`。多参考答案仍需评测器支持。

`python -m data.sft.dialogue_adjudication apply --candidate-dir <候选目录> --approvals <审批文件> --output-dir <新候选目录>` 验证完整审批、原始输入哈希和现有保留代表，输出逐条变更记录并独立复扫全部重建候选。若裁决移除了既有去重代表，当前入口拒绝应用，需要从原始输入重新规划该组。输出仍受正式发布门禁约束。

云端定向回归 24 项通过，覆盖审批后重建、原始文件不变及过期、重复、缺失和不支持的审批。真实样本候选已导出到 `/hy-tmp/lccc-adjudication-real-review/`，覆盖 169 组异答和 3 条部分重叠。真实审批尚未提交。
