# NanoChat Run 5 · RTX 3090 验收

Run 5 的云端工作目录为 `/hy-tmp/run5-wiki-3090`。源码来自本地分支
`fix/run5-full-pipeline` 的工作区快照，包含当时未提交的改动。CUDA 训练和
验证继续使用 `/hy-tmp/nanochat-run4-env/bin/python`。ModelScope SDK 和
锁定的 tokenizer 测试依赖安装在 Run 5 的独立目录。

清理前对照模型文件清单，共删除 97 个 Run 4 模型和优化器文件，
8,089,374,999 字节。清单与执行结果保存在 `reports/old-model-inventory.tsv`
和 `reports/old-model-cleanup.json`。Run 4 的日志、检索样例、评测报告、
语料、tokenizer 与压缩证据仍可查阅。

## 数据与当前结果

| 验收项 | 实测或检查结果 |
| --- | --- |
| GPU 与运行环境 | RTX 3090 24 GiB、SM86、驱动 570.172.08、Torch 2.9.1+cu128、CUDA 12.8、原生 BF16 |
| 原始语料 | ModelScope 中文维基百科，版本 `e370236e81d76e94f45dde40e724d469d224c8c2`，520,671,126 字节、254,547 条 |
| 原始文件一致性 | SDK 下载件和官方发布指针的 SHA-256 均为 `019a353455d4d4d456461d6d0bc8a1279e33313f84c3021592689a3d0d10d9d5` |
| 正文适配 | 读取 `completion`，保留原始行索引；适配阶段拒绝 0 条，替换 6 个异常控制字符 |
| Parquet 首轮转换 | 两次独立转换的分片 SHA-256 一致，共校验 7 个分片，跨 split 精确重复检查通过 |
| 外部 FA2 的 Compile + Graph | 原样复现捕获期间的 RNG 错误与 Dynamo offsets 形状 guard 失败。修复后回放 3 次、回退 0 次；Graph 相关 29 项测试通过 |
| 严格 BF16 数值基线 | 182 项通过、20 项失败。保留原阈值，记录量化输入的 FP32 参考与厂商算子误差 |

近重复审计与数据准入有独立状态。Tokenizer、缓存和 BASE 按顺序读取状态文件，
只有完整的上游阶段通过后才进入下一阶段。常规 BASE 训练使用指定的 Wikipedia
语料与新 tokenizer。长上下文资源探针单独使用两份已有溯源的 Gutenberg
长文档，重新训练并比较恢复结果。

## 复现入口

```bash
export NANOCHAT_RUN5_PYTHON=/hy-tmp/nanochat-run4-env/bin/python
bash scripts/reproduce_run5_wiki_acceptance.sh /hy-tmp/run5-wiki-3090 source
bash scripts/reproduce_run5_wiki_acceptance.sh /hy-tmp/run5-wiki-3090 data
NANOCHAT_RUN5_WIKI_VARIANT=clean \
  bash scripts/reproduce_run5_wiki_acceptance.sh /hy-tmp/run5-wiki-3090 data
```

仅在完整近重复扫描找到跨 split 候选时使用 `clean`。隔离使用固定优先顺序
train > val > test，将候选对中靠后的文档放入隔离记录，原始文件与首轮转换结果保留。
清理版重新转换两次并重新执行精确和近重复审计。

后续阶段参数有 `tokenizer`、`cache`、`short`、`resume`、`base`、`eval`、
`retrieval` 与 `long-resource`。`source` 可以使用由
`NANOCHAT_RUN5_MODELSCOPE_PYTHON` 指定的独立 SDK Python。

## 改动对应证据

| 路径 | 改动及验证 |
| --- | --- |
| `scripts/prepare_run5_wiki.py`、`configs/data/wikipedia_zh.yaml` | 绑定官方数据版本、校验原文件、提取正文并稳定划分；真实转换及 `tests/test_run5_wikipedia.py` |
| `data/parquet/quality.py`、`scripts/quarantine_run5_wiki.py` | 直接审计源文档 ID；按 held-out 词片段文档频率排序，仍以精确 Jaccard 判定；与穷举候选对照测试 |
| `nanochat/gpu_profiles/graph.py`、`tests/test_graph_single.py` | 预热就使用与捕获相同的固定容量 offsets，避免捕获期间重新编译；真实外部 FA2 通过回放检查 |
| `scripts/train_retrieval_curriculum.py`、`scripts/bench_data_context.py`、`scripts/prepare_run5_retrieval.py` | 分离专项训练和冻结评测，隔离训练、开发和同池未见配对，保存背景与配对摘要；验证干扰记录也遵守配对划分 |
| `scripts/audit_run5_tokenizer.py`、`scripts/accept_run5_inference.py` | 添加真实文本 round-trip、稀有 Unicode、特殊 token、固定 checkpoint 的 KV Cache、Prefix Cache 和连续批处理验收 |
