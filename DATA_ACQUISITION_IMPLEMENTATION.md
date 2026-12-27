# 数据采集实现记录

本次增量修复聚焦任务数据缓存。`tasks/common.py::load_hub_dataset` 在下载分片并完成临时文件原子替换后，计算每个分片的大小和 SHA256，随 Manifest 最后发布。读取时通过 `nanochat/task_cache_integrity.py::shard_issue` 校验；`nanochat/offline.py::_task_cache_issues` 复用同一校验逻辑。原始 Parquet 字节不被改写。

新 Manifest 仍使用 `cache_version: 1`，增加可选的 `integrity` 映射，键为分片文件名，值含 `size` 和 `sha256`。旧缓存不含该字段，保持可读，但只能验证文件存在且非空。升级旧缓存需要基于可信来源重新采集；不将首次本地哈希冒充上游校验。

运行入口仍为调用 `load_hub_dataset(repo_id, subset, split)` 的现有任务代码。固定 ModelScope 清单的独立入口为 `scripts/fetch_training_corpora.py`。本次未建立本地、HTTP、Hugging Face 的统一采集 CLI。
