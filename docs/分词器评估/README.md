# 分词器评估

本目录的子目录存放历史分词器评估报告。当前训练命令将 `training_manifest.json` 写入分词器输出目录。

- `training_manifest.json` 记录训练配置、采样来源和词表诊断。
- `tokenizer_benchmark.json` 记录样本压缩率和编码吞吐。
- `tokenizer_evaluation.json` 记录人工标注集的中文分词边界指标。
