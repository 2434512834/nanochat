# 数据与分词器专项

本报告绑定 [总审计中的本地内容清单](FULL_REPOSITORY_AUDIT.md)。 本地原始数据存在实证重叠。已为全部三个单卡启动器生成独立的训练和验证视图，原始 Parquet、教师输入、现有检查点保持原样。**只通过了规定粒度的精确匹配检查**。未获得盲测集，无法保证全局无污染。

## 两次全量检查

|源|训练行数|原验证行数|原始重复信号|隔离后验证行数|
|---|---:|---:|---|---:|
|data/base|172,032|84,992|10 条训练记录命中验证，验证内部有 2 条重复|84,984|
|data/dialogue|6,820,506|20,000|按未裁尾完整消息序列有 1 条训练记录命中验证。按任一用户轮次命中有 127,291 条训练记录，含常用短句|18,692|

[第一次观测](../../outputs/deep_text_audit/counts.json)使用 NFKC 和空白归一后 SHA-256，统计命中验证的训练行和验证内部重复。一个验证问题可命中多条训练记录。两组原始训练、验证均未精确命中本次 65 个唯一开发题用户文本。没有独立 test 分片。初查的 bad_or_odd 计数在第二次按 tasks/lccc.py::classify_lccc_turns 验证，训练 2,334,446、验证 5,801 条均是未答尾轮。有效完整对保留，尾轮不监督。

实际清理用 scripts/text_inventory.py::stage_inputs。只保存验证用户键集合，训练分片逐一复制后流式比对，BASE 使用完整文档，对话使用保留的每轮用户文本。训练命中开发题或出现不可用记录时终止。删除视图中与训练或 dev 重合的验证行，同一验证键仅保留第一次，跨两个目录一起查。分片路径递归顺序对应 nanochat/dataset.py。清洗不会重写训练答案。该策略偏向剔除通用短问题，验证分布会改变，不能与旧成绩直接拼接。

[视图清单](../../outputs/text_data/e1d3f66a9730ad12464e291aff70c630a05a48a6c52875170a24c9e91b00ef1d/manifest.json)含原件和输出分片哈希。排除清单 9,149,848 行，保留重复项，SHA-256 为 `174afd6d5896952c2759953c253289f8b7ddd57b9f20a7972015e3e73b572fe1`。同一目录锁、临时目录和原子发布避免复用半成品。缓存命中复核原始和生成文件。新增视图约占 1.74 GiB，扩大数据时需预算额外副本、逐行 65 字节索引和验证键内存。

- `--plan` 预览配方，`--check` 检查 Parquet 结构、阶段 JSONL 和教师。首次 `--stage-data` 在 outputs/text_data 构建，后续校验复用。真实 `--run` 自动执行同一路径。旧目录的 plan 不能直接套用新布局，拒绝混用。直接调用底层单阶段 CLI 没有这个启动器提供的全局隔离保障。
- training_cycle.run_cycle 把视图与清单摘要写入计划，严格周期在产生候选时发布 training.sha256。eval/strict.py::check_split 在开发集选择前拒绝替换过的清单，最终报告检查已冻结的 dev/训练排除集。外部或旧版手工创建的候选包仍需使用可信清单。严格评测以外部提供的样本指纹为依据，未认证报告生成者。
- MID、索引、蒸馏、RLVR、DPO、continual、repair 另受 pipeline_audit、SplitGuard、training_hashes 等约束。Parquet 与所有后训练验证 JSONL 之间的任意子串、翻译、同源改写、答案泄漏和隐式标签不在此次证明内。正式前需按来源和模板家族再分组，做 shingle 候选复核，对冻结外测题做跨源去污染。

## 从数据到梯度

1. tasks/common.py 的 Hub 缓存逐片写入并检查，清单最后发布。test_offline_preflight 覆盖失败清理、缓存缺片和离线拒绝。断片重试与任意 HTTP Range 续传能力有区别。此次未发起公网语料下载。
2. data/parquet/quality.py 处理来源、规范化、分片和近重报告。训练源权重与滑动课程见 scripts/mid_train.py::compile_plan 和 stage_train.py::sampling_schedule。对 1 与 1e−25、合计溢出、全零和非法 rank 加保护，FairSampler 保留余量、来源计数及跨 epoch 的互素步长。覆盖 test_training_fairness、test_stage_training、test_text_integrity。
3. scripts/tok_train.py::sampling_inputs、nanochat/tokenizer.py 与 rustbpe 扩展按训练分片采样，单卡配置词表 32768。实卡随机初始化前训练 BPE，用中英、数字、换行做往返。test_tokenizer 对 Unicode 和字面控制符、重复 ID 与词表边界回归。训练语料指纹与模型 tokenizer SHA 分开验证。未在此项目重建 Rust 扩展，已安装版本见总表。
4. BASE 按 BOS 起始，输入输出错一位，独立文档掩码防止上一文档预测下一文档开头，BASE / SFT 填充和无监督位用 −1。独立的后训练 encoding.py 掩码用 −100。位置是否归零与独立注意力是两个选项。对话监督按角色保留回复和 assistant_end，忽略问题、尾部未答轮和 padding。DPO 的助手历史不参与两个候选回复的打分。逐 token 与加权目标区别见 test_document_boundaries、test_training_routes、test_reasoning_weighted_distributed。
5. 默认 Qwen4-35B-A3B 走离线文本蒸馏。32 个原始问题，20 训练、6 验证、6 拒绝。新增核验原始提示 SHA、逐行答案、ID、分区与拒绝列表。新导出包自带问题，旧外部包在缺少原问文件时只能核验其自身。last_line 只验证最后一行，不能据此认证推导过程。测试 test_qwen4_teacher 同时检查目标重分词和回答掩码。
6. BASE loader 恢复已提交游标与打包缓存，SFT 保存 ConversationPacker、样本计数和验证绑定。四步重放和故障结果见 [恢复审计](CHECKPOINT_RESUME_AUDIT.md)。BASE 当前训练集按小词表探针约 1.13 亿 token，正式预算的重复暴露见 [策略审计](TRAINING_STRATEGY_AUDIT.md)。
