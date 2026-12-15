# 分词器审计

`scripts.tok_train` 只取训练分片。它分别记录请求词表大小、实际词表大小、抽样流和快照哈希。检查点核对 tokenizer 指纹和实际词表。模型将内部 padded vocab 裁剪到真实词表后给出 logits。

边界验证包含空字符串、中文、标点、英文、数字、空白、Emoji、扩展汉字、组合字符、多行长文本和形似特殊 Token 的普通文本。单条、单线程批量及多线程批量的结果按 Token ID 比较。空语料、全空白、失效文件、过小语料和快照不匹配由 tokenizer、溯源及数据测试覆盖，详见 [06_TEST_RESULTS.md](06_TEST_RESULTS.md)。

训练和抽样重放的结果见 [17_ACCEPTANCE_REPORT.md](17_ACCEPTANCE_REPORT.md)。本轮未改变特殊 Token ID 或训练词表上限策略。
