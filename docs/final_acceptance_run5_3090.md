# NanoChat Run 5 · RTX 3090 验收

Run 5 的云端工作目录为 `/hy-tmp/run5-wiki-3090`。源码来自本地分支
`fix/run5-full-pipeline` 的工作区快照，包含当时未提交的改动。CUDA 训练和
验证继续使用 `/hy-tmp/nanochat-run4-env/bin/python`。ModelScope SDK 和
锁定的 tokenizer 测试依赖安装在 Run 5 的独立目录。

清理前对照模型文件清单，共删除 97 个 Run 4 模型和优化器文件，
8,089,374,999 字节。清单与执行结果保存在 `reports/old-model-inventory.tsv`
和 `reports/old-model-cleanup.json`。Run 4 的日志、检索样例、评测报告、
语料、tokenizer 与压缩证据仍可查阅。

## 验收结果

总体结果为 **FAIL**。数据重建、正常 BASE 训练与推理、精确续训和 1M 资源档位通过。
严格数值回归与 128 token 独立检索仍失败，更长检索按门槛停止。

| 验收项 | 实测或检查结果 |
| --- | --- |
| GPU 与运行环境 | RTX 3090 24 GiB、SM86、驱动 570.172.08、Torch 2.9.1+cu128、CUDA 12.8、原生 BF16 |
| 原始语料 | ModelScope 中文维基百科，版本 `e370236e81d76e94f45dde40e724d469d224c8c2`，520,671,126 字节、254,547 条 |
| 原始文件一致性 | SDK 下载件和官方发布指针的 SHA-256 均为 `019a353455d4d4d456461d6d0bc8a1279e33313f84c3021592689a3d0d10d9d5` |
| 正文适配 | 读取 `completion`，保留原始行索引；适配阶段拒绝 0 条，替换 6 个异常控制字符 |
| Parquet 首轮转换 | 两次独立转换的分片 SHA-256 一致，共校验 7 个分片，跨 split 精确重复检查通过 |
| 全量近重复复审 | 首轮在 254,546 条正文中找到 2,777 个候选对。隔离 165 个文档后独立重转两次，分片 SHA-256 一致，254,381 条正文全量复扫检出 0 个候选对 |
| Tokenizer 与缓存 | 新训练 16,384 词表的 BPE 通过语料重放和 round-trip 检查。禁用、冷缓存、热缓存的前五批输入、标签与文档位置逐位一致，恢复的两个批次也逐位一致 |
| BASE 短训与过拟合 | 1、4、20 步均完成。20 步的稳态区间实测 88,527 token/s。单批 50 步 loss 从 9.70383 降至 0.25548，梯度全部有限 |
| 43M 精确续训 | 连续 100 步与第 50 步提交 checkpoint 后退出、恢复至第 100 步的结果逐位一致；证据在 `resume43/determinism_comparison.json` |
| 正式 BF16 BASE | SDPA 完成 1,000 个更新，名义输入 4,096,000 token，实际参与监督 4,037,599 token。稳态吞吐 85,277 token/s，CUDA 峰值分配 1,347.30 MiB，checkpoint ID `2c13bf9f3f4b415b961f60b02d4ca6e0` |
| 全量 Val/Test | 同一最终 checkpoint 评估至两个 split 耗尽。Val BPB 2.22175，6,479,130 个有效目标；Test BPB 2.22292，6,718,265 个有效目标 |
| 单阶段 BASE 生成 | 三个中文提示分别生成 16、32、64 个 token。直接解码、Prefix Cache 和 ContinuousBatch 的贪心 token 一致，Prefix Cache 实测命中 3 次。输出明显重复，例如「中国的首都是」续写为「中国古代中国古代…」，仅通过运行链路验收 |
| 外部 FA2 的 Compile + Graph | 原样复现捕获期间的 RNG 错误与 Dynamo offsets 形状 guard 失败。修复后回放 3 次、回退 0 次；Graph 相关 29 项测试通过 |
| 严格 BF16 数值基线 | 182 项通过、20 项失败。保留原阈值，记录量化输入的 FP32 参考与厂商算子误差 |
| GDN BF16 前向与反向 | packed 与 unpacked 边界测试 20 项通过 |
| 长上下文资源 | 8192、32768、131072、524288、1048576 token 档位均通过，模型、优化器与加载器恢复逐位一致。1048576 档位完成三次更新，峰值分配 21.63 GiB，有效吞吐中位数约 8,545 token/s |
| 独立检索门槛 | 新 GDN 模型训练 512 步后冻结。128 token 固定、留出场景均为 0/3，独立检索为 0/30。同池未见配对及三类反事实准确率均为 0%。原始证据在 `retrieval-eval/128.jsonl`，更长检索阶梯按门槛停止 |
| 完整回归 | `compileall` 通过。指定 pytest 回归组 459 通过、20 失败。失败集合与初始严格数值基线一致，包含 1 个 Sparse LM Head 实例与 19 个外部 FA2 实例 |

近重复审计与数据准入有独立状态。Tokenizer、缓存和 BASE 按顺序读取状态文件，
只有完整的上游阶段通过后才进入下一阶段。常规 BASE 训练使用指定的 Wikipedia
语料与新 tokenizer。长上下文资源探针单独使用两份已有溯源的 Gutenberg
长文档，重新训练并比较恢复结果。

真实文章固定子集基准覆盖 3,000 条正文，每个版本重复三次。两版候选对的摘要一致。
词频顺序将计算 Jaccard 的候选从 207,320 降到 36。子集用时中位数从 2.74 秒升到
4.13 秒，包含构建词频顺序的开销。全量旧扫描超过 15 分钟仍处于首个训练分片，随后停止。
新实现完成全量扫描。两版全量均完成的成对用时目前缺失。

8 个序列长度的注意力补充诊断使用相同 BF16 输入的 FP32 Math 作参考。外部 FA2
前向和 Q/K/V 梯度的最大相对 L2 分别为 0.00201、0.00274、0.00318 和 0.00299。
同一组 BF16 输入下，BF16 Math 的对应最大误差都低于 0.00174。Sparse LM Head
诊断中，BF16 输入梯度与量化输入 FP32 参考的相对 L2 为 0.00166，权重梯度在此
诊断中逐位一致。上述误差用于定位原严格测试的失败，正式 BASE 采用 SDPA。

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
| `scripts/reproduce_run5_wiki_acceptance.sh` | 缓存恢复测试按加载器返回的未消费位置对齐；禁用、冷、热及恢复四组真实结果核对通过 |
| `scripts/accept_run5_inference.py` | 将 checkpoint 加载移出推理模式，给模型张量保留 Prefix Cache 所需的版本计数。首次零命中，修复后实际命中三次，直接推理和批处理输出一致 |
