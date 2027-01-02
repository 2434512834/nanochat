# 分词器评估

每次新训练通过自动评估后，报告存放在本目录下的独立子目录中。训练命令的 `evaluation_archive` 字段给出从仓库根目录出发的相对路径。

- `training_manifest.json` 记录训练配置、采样来源和词表诊断。
- `tokenizer_benchmark.json` 记录样本压缩率和编码吞吐。
- `tokenizer_evaluation.json` 记录人工标注集的中文分词边界指标。
