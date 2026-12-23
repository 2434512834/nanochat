# 离线 Parquet 精确去重与分片恢复实验

## 修改前记录

目标为可选的中文对话和 BASE 数据视图，优先保证同一输入可恢复、训练与验证隔离、原件和历史训练产物不变。只读取本地代码基线，不读取版本库。WSL Linux 6.18.58.1、i5-12490F、Python 3.12.3、PyArrow 21.0.0、SQLite 3.45.1、filelock 3.19.1、PyTorch 2.9.1+cu128，禁用 GPU。已读 `docs/regression-audit-policy.md`、现有数据与恢复审计，核对实际数据接口。

| 路径 | 本地 SHA-256 |
|---|---|
| scripts/text_inventory.py | 31bf7941e808dca31814b523d642a28737917a80587bea89e180911d147060fa |
| nanochat/training_routes/admission.py | 4792c3d03ea06c27e61a66086ee58960c642aba02480dd56300d9af712517c71 |
| scripts/launch_text.py | 660c0f740f9e25d48daacf7d4db2cf76966dd7b19e1b7b6f737d5e042cb26496 |
| scripts/training_cycle.py | b7b3e3d199de2d8f913d6a1fb173b2199b5c2b9bb76d02836da5629712a2d53b |
| tests/test_text_integrity.py | 66a7264b827862d97cedf10ea9a17375901f7411337378937e793d9ad7598d70 |

原调用链为 `scripts.launch_text.check_inputs → scripts.text_inventory.prepare_view → files / stage_inputs / identities → nanochat.dataset.get_parquet_paths / tasks.lccc.classify_lccc_turns / admission.questions → bind_view → scripts.training_cycle.run_cycle → verify_view → BASE、SFT、eval.strict.check_inventory`。原始视图只接受明确的训练与验证来源，按 NFKC 及空白折叠后的 SHA-256 区分提示。训练与开发题相撞则拒绝，验证去除重叠。已确认 `stage_inputs` 原样复制所有训练分片，训练内部重复仍保留，视图只在整组成功后缓存。`data/parquet/quality.py` 有另一条清洗与近重审计路径，不应据此假定启动器已做了训练去重。当前 BASE 训练 2 片 172032 行、验证 1 片 84992 行，对话训练 69 片 6820506 行、验证 1 片 20000 行。实际重复率须另测。

## 对照源码与选择

- Hugging Face 的 [DataTrove 精确去重](https://github.com/huggingface/datatrove/blob/main/src/datatrove/pipeline/dedup/exact_dedup.py#L27-L139) 将内容提取、保留优先级和签名分开，[任务调度](https://github.com/huggingface/datatrove/blob/main/src/datatrove/executor/base.py#L92-L161) 可跳过完成的任务。借鉴分片恢复，增加内容和策略身份及分片校验。其 [FineWeb 原始流水线](https://github.com/huggingface/datatrove/blob/main/examples/fineweb.py#L70-L160) 使用 MinHash、分桶、聚类与过滤，不应把该流程称为全文精确去重。
- [Marin 的分组去重](https://github.com/marin-community/marin/blob/main/lib/marin/src/marin/processing/classification/deduplication/exact.py#L50-L87) 先按标识确定代表，再对重复项做标记。[端到端测试](https://github.com/marin-community/marin/blob/main/tests/integration_test.py#L104-L143) 把精确去重与合并筛选分离。这里按来源内稳定分片路径和行序保留首次完整样本，同问不同答均保留。选择可解释，无需集群。
- [Dolma 代码](https://github.com/allenai/dolma/blob/main/src/deduper.rs) 与[用法](https://github.com/allenai/dolma/blob/main/docs/deduplication.md) 有文档和段落两种范围以及 Bloom filter。误报可能误删低频回答，此处不用概率滤器做最终裁决。[OLMo 数据迭代器](https://github.com/allenai/OLMo/blob/main/olmo/data/iterable_dataset.py#L85-L150) 以种子、epoch 和全局索引恢复训练顺序。[Megatron 预处理](https://github.com/NVIDIA/Megatron-LM/blob/main/tools/preprocess_data.py#L139-L184) 以分区和文档长度构建索引。这里仅在离线视图引入分片级恢复，打包和训练游标继续由原加载器负责。

## 计划、风险与验收

预计只增加 `scripts/prepare_exact_view.py`、`tests/test_prepare_exact_view.py`、可重放的 `research/benchmark_exact_view.py` 和本记录。保留现有入口、原始数据、词表、权重与配比。另建内容寻址目录，按分片保存去重结果和可重建的索引。仅在完整复验后发布兼容 `verify_view` 和 `bind_view` 的目录。假设收益为减少训练内部重复与中断重做，尚未证明冷启动更快或模型质量提高。

| 风险 | 预防与验收 |
|---|---|
| P1 误删合法对话、开发题污染、丢失来源列 | 正文按字节，问答按完整保留轮次。同问不同答、奇数尾、同一分片及跨分片重复、嵌套目录、全角字符、开发集、空集、异常列、长文本和附加元数据均核对。 |
| P1 缓存身份漂移、临时文件当成完整结果、并发覆盖 | 校验源与开发题、分片载荷和清单。模拟损坏、并发、源变化和进程强退，检查同一版本续跑与独立重跑产物。 |
| P2 冷启动耗时及额外空间、行组变化导致次序变化 | 同源数据做多次预热与计时，记录行数、均值、标准差、变异系数、CPU、缓存体积。通过实际 CLI、原加载器和小模型更新比较连续与恢复产物，不推断 GPU 路径。 |

关联历史风险为规范 4.3、4.6、4.7、4.9。控制训练样本筛选、元数据验证、重复权重及吞吐，避免修改 AMP、CUDA、优化器、注意力、生成或分布式路径。新数据视图须使用独立训练目录，不能改写历史检查点所绑定的数据。

## 实施与启用

**PASS WITH LIMITATIONS。** 新能力属于可选的离线数据预处理。原训练路径默认不变。实测每次冷构建更慢，占用更多磁盘，因此不替换默认流程。与 [SmolTalk 生成脚本](https://github.com/huggingface/smollm/blob/main/text/data/smoltalk/magpie_ultra_v1/pipeline.py#L477-L556) 使用质量标注、嵌入和 FAISS 近邻不同，本轮只对可明确界定的重复进行筛选。未把英语分类器阈值移植到中文。

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1
python -B -m scripts.prepare_exact_view --source data --cache outputs/exact-views --plan runs/formal_cycle.json
python -B -m research.benchmark_exact_view --repeat 5
python -B -m pytest -q -p no:cacheprovider tests/test_prepare_exact_view.py tests/test_text_integrity.py tests/test_dataloader_resume.py --tb=short -rs
```

第一条 Python 命令为可选全量用法，本轮仅用临时数据运行该 CLI。第二条从本地实际分片提取固定前缀，所有输出位于独立临时目录。第三条为最终定向回归。训练集请指向打印目录的 `base`、`dialogue` 子目录，按原参数 `--dataset-path`、`--sft-dataset-path` 传入。已有计划可使用下列调用，保留原始输入预检和指纹验证。示例的 `spec` 为 `launch_text.build_plan` 生成的**新**计划，含独立 run_dir，要求从仓库根目录执行。

```python
from pathlib import Path
from scripts.launch_text import check_inputs
from scripts.prepare_exact_view import prepare_exact_view
from scripts.text_inventory import bind_view

view, manifest = prepare_exact_view(Path("data"), Path("outputs/exact-views"), check_inputs(spec))
bind_view(spec, view, manifest)
```

停用时仍用原启动入口和原视图。已从新视图启动的训练必须继续绑定同一视图。CLI 按计划给出的 SHA-256 载入开发题，**不代替**完整的跨阶段 `check_inputs` 和选择门禁。

- DT1，P2。原入口无法按分片恢复。新 `scripts/prepare_exact_view.py::_prepare_part` 在同一文件系统提交分片目录，绑定输入序号、路径、版本与内容摘要。已提交分片校验清单、Parquet、训练键和提示清单。恢复时用已提交键重建临时 SQLite 唯一索引，避免复用中断时的数据库状态。键占 32 字节，加上索引和存储开销。内存主要由验证键集合、每片一字节每行的选择掩码和 Arrow 批次组成。
- DT2，P1 风险。把相同问题当成相同答案会误删监督。`_row` 按 BASE 原始 UTF-8 正文，或对话已完成问答与行为标签的结构化值生成 SHA-256。未回答尾轮按现有 LCCC 语义不计入键；保留的原始行仍保留尾轮与来源字段。仅保留稳定顺序的首次记录。全重复分片不产生空 Parquet，保留排除计数。有效权重随重复数减少而变化，需要重新评估来源覆盖。训练去重与用于开发集、验证集隔离的规范化提示键是两套独立判定。
- DT3，P1 风险。源数据暂时变化后复原可能污染已完成分片。`_snapshot` 只允许已核对字节的临时副本进入筛选。新版本身份包括原始清单、开发提示、算法版本、Unicode 与 Arrow 版本。文件锁、分片校验及最终 `verify_view` 通过后才发布整个视图。清单摘要只防意外损坏。部分损坏时明确失败，换全新缓存重建，不主动删除任何可疑内容。

## 验收与局限

最终 **61 通过，0 失败，0 跳过，9.57 秒**。新用例验证 CLI、LCCC、来源列、跨片去重、同问不同答、不同标签、超长文本、空片、拒绝不合格样本、训练与开发集冲突、全角提示归一、并发、链接与源变化、分片四类文件损坏、发布后清单损坏。第 3 片提交后真实子进程 `os._exit(75)`，6 片夹具恢复时只再次筛选后 3 片，与独立构建的清单和载荷 SHA-256 一致。已有数据完整性和加载器游标测试一起回归。进程硬退出可能留下临时目录，不会作为正式结果载入。未验证突然断电、远程文件系统、恶意重签、全量 682 万条对话或分布式训练。

性能基准每类每个 split 最多取前 4 片，每片只取 BASE 1024 行、对话 4096 行，共 8 片 23552 行，分片指纹集合摘要 `a585a5dc9e62519733be1e9b47c1dcf246c8cf35eb32490cef2c2c9e8f258997`。BASE 训练 2048 全保留，中文对话训练 16384 行去除 14 个重复，保留 16370 行，独立元组有序去重参考逐条一致。两组 BASE 验证均保留 1024 行，对话验证均保留 4034 行、排除 62 行。不是全量去重率。

同一进程内预热一次，每轮新缓存、交替顺序，5 次样本标准差。首轮 A / B / B 恢复均值 0.421 / 0.807 / 0.334 秒，增加首个重复附近的训练对照后，重跑得到下表。恢复耗时从 6 个训练分片已提交处重新计时，仍重建索引、读取验证和发布，不含之前的处理成本。等效行数每秒按全体输入除以恢复耗时计算。磁盘为结束后保留的缓存字节，非构建峰值。

| 方案 | 墙钟秒 ± 标准差 | CV | 进程 CPU 秒 / 墙钟 | 等效行数每秒 | 磁盘字节 |
|---|---:|---:|---:|---:|---:|
| A 原视图 | 0.4680 ± 0.0374 | 8.00% | 100.8% | 50320 | 12151945 |
| B 新视图 | 0.8409 ± 0.0728 | 8.66% | 95.3% | 28007 | 24895363 |
| B 中断后重启 | 0.3663 ± 0.0224 | 6.11% | 91.0% | 64301 | 24895363 |

新视图冷构建时间增加约 79.7%，保留分片与独立发布副本约占 2.05 倍空间。重启相对 B 完整重做节省约 56.4%，相对 A 从头构建节省约 21.7%。未清除文件系统页缓存。CPU 单机预处理无 GPU、CUDA、编译或最低显存要求，Windows 原生未验。两类 GPU 的内核、显存、吞吐和训练稳定性不能从本次 CPU 数据处理基准推出。

训练探针使用本地 `LCCC → render_conversation → GPT → evaluate_sft_metrics`，独立字节词表 265 项，FP32、SDPA、随机种子 142、1 层宽 64、1 头、上下文上限 512，每次一条完整对话，AdamW 学习率 0.001、无衰减、裁剪 1。每次更新断言有限 Loss、非零有限梯度范数和实际输出头变化，记录输入、监督、裁剪后梯度与更新后参数的字节摘要。固定 4 条验证样本、396 个监督目标。

| 片段 | 每步损失 | 裁剪前梯度范数 | 验证 CE / BPB |
|---|---|---|---|
| 前四条，A、B、B 恢复一致 | 5.58108、5.56958、5.54655、5.52779 | 1.44952、1.06786、1.13733、1.36011 | 5.49503 / 7.92646 |
| 第一次顺序变化前两条起，A | 5.58058、5.55991、5.56249、5.52711 | 1.71296、1.84700、1.73115、1.51746 | 5.51604 / 7.95705 |
| 同区间，B 与 B 恢复一致 | 5.58058、5.55991、5.54323、5.54862 | 1.71296、1.84700、1.51703、1.40597 | 5.51562 / 7.95642 |

首个顺序变化在序号 3660（从 0 开始），训练轨迹随输入变化符合预期。B 与 B 恢复在变化窗口的摘要均为 `0d8f193987971e2dd308d2d9c8328a993949ba8553b144c31dfafa11f0a9bd0f`。该测试比较数据视图恢复后的训练输入和更新，未恢复模型优化器或 scheduler。完整训练恢复见 [已有专项审计](../CHECKPOINT_RESUME_AUDIT.md)。四步结果不足以判断收敛或质量提升。近重复、翻译改写、语义泄漏、PII 与来源偏置仍需独立抽样复核。

## 第二轮缓存与字段复核 · 修改前

WSL CPU 隔离临时目录，初始 SHA-256 前缀为 `scripts/prepare_exact_view.py 616dac1767e7`、`tests/test_prepare_exact_view.py 5916155d95fe`。复现恢复时 _part_files 通过后、SQLite 读取前同长替换 keys.bin，首片 first、后片 first/second 错误发布 first/first，且 verify_view 通过。另复现 LCCC 将未知 expected_behavior 忽略，同问答的 None 和拼写错误标签留下两个相同训练样本。缺 turns 的训练片抛出 KeyError。历史风险涉及重复、训练遗漏、缓存恢复与源字段校验。拟核验数据库实际消费的字节流、拒绝未知行为和缺列、提升缓存版本隔离旧结果。验收包含同长变更、完整重建、合法与未知标签、缺列和现有中断回归。保留原分片和旧缓存，训练权重与发布目录不做原地修改。

### 修复与复测

- P1，`_prepare_part` 对 SQLite 实际读取的逐条 32 字节签名求摘要，核对条数、尾部和收据摘要，遇重复键或不一致立即退出，丢弃本轮临时索引。版本改为 `exact-pairs-v2`，不复用 v1 缓存和中间片。旧路径保留，v2 必须冷构建，旧训练目录不能假定可直接续用。
- P2，`_row` 只允许缺失或 null、answer、clarify、refuse。训练和验证均在读取前校验必填列，缺列或重名直接报错。训练分片曾在此处抛出 KeyError，验证分片会先读取隔离键，故同样提前校验。
- WSL Linux CPU 离线执行 `python -m pytest -q -rs -p no:cacheprovider --tb=short tests/test_prepare_exact_view.py`，18 项通过，0 失败，0 跳过，10.66 秒。额外临时故障注入验证修改旧源片后结果为 new、first、second，预先破损和读取前同长变更均被拒绝。将真实修复任务 dev、validation 首条提示分别拷入临时 BASE、对话训练片，修前 `launch_text.main(["rtx", "--stage-data", "--exact-view", "--no-teacher"])` 通过且训练清单包含两者。补齐保留集后分别复测，均以退出码 2 在第 1 行拦截。
- 结论为 **PASS WITH LIMITATIONS**。以上为隔离进程及受控文件变更，未模拟物理掉电、恶意重签或网络文件系统。前文 v1 计时不能直接归入 v2。

## V2 全量入口实测

主启动器已支持可选的 --exact-view。运行 bash runs/3090.sh --stage-data --exact-view 冷建用时 417.871 秒。再运行 bash runs/4060_full.sh --stage-data --exact-view 校验复用，用时 21.720 秒。两次输出 JSON 键显示顺序不同，解析后目录、所有计数与发布清单一致。这是一次构建和一次复核，不能作多次性能结论。

共 73 片，绑定 1688 个独立留出问题标识，视图约 2.1 GiB，保留分片约 2.3 GiB。旧版中断分片约 904 MiB，继续保留以免误删。BASE 训练 172032 → 172022，对话训练 6820506 → 6716835。BASE 验证 84992 → 84984，对话验证 20000 → 18692。两类验证因重叠共减少 1316，包含验证内重复等情形，不能全部解释为训练集泄漏。未自动丢弃含独立开发题的训练样本，遇到就拒绝。详见 [结果清单](benchmarks/exact_view_v2.json)。

V2 使用 Linux 临时目录保存可丢弃的 SQLite 索引，分片和发布目录仍在同一卷，保证同盘改名。实际操作系统故障、网络文件系统锁和存储耗尽尚未验收。全量数据未重训到收敛，先前八片实验的 loss 不能外推至全量。
