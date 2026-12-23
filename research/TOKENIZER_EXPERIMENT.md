# 中文 Regex Byte-level BPE 独立对照

## 1. 修改前基线与验收计划

2026-12-24，WSL Linux，本地文件 SHA-256 对照 [项目基线](MASTER_PLAN.md)。已读回归规范、`DATA_TOKENIZER_AUDIT.md`、`docs/tokenizer_optimization_plan_2026-12-14.md`、现有入口、协议及测试。按用户约束不查询版本库，不动旧产物和默认配置。关键文件 SHA-256 前 12 位如下。

| 路径 | 修改前摘要 | 调用关系 |
|---|---|---|
| `nanochat/training_config.py` | 0d894a3b142d | 训练默认词表 32,768，见第 3 行及 `runs/4060.yaml:4–5`，`runs/formal_cycle.json:26` 也显式指定。13,000 见 `runs/reasoning_smoke.yaml:9` 和 `runs/reasoning_a100_candidate.yaml:18–20`，后者要求固定快照。历史文档的默认值不能代替现有入口 |
| `scripts/tok_train.py` | a5cb3bc98a2a | main → _train_or_reuse → text_iterator → RustBPETokenizer.train_from_iterator。正式路径会洗牌、截窗、绑定有序采样流和版本，独立实验改用可核对的同源顺序流 |
| `nanochat/tokenizer.py` | 154cce1bd9ea | 正则预切分、Rust BPE、tiktoken、普通编码与特殊 ID 分离、快照加载。生成、训练和评测共用 |
| `tasks/lccc.py`、`nanochat/chat_protocol.py` | 11caeac26684、d4b9576783c5 | classify_lccc_turns 保留完整轮次，render_conversation 构造角色 ID 与监督掩码 |
| `eval/tok_eval.py` | 7b2bba01ab72 | 既有压缩对比入口使用预训练对照词表。此实验加同语料、两尺寸、重复计时、独立验证集和对话语义核对 |

**资产核对。** 检查当前工作区的产物目录、WSL 项目缓存和 nanochat-data。读取 `~/.cache/ncdeep.zWQoXG9R/verified_rtx/tokenizer/tokenizer.json` 与 `~/.cache/ncaudit.mEbnHQ5m/qwen-ce.THzbLi/tokenizer/tokenizer.json`，均可按当前正则解析为 32,768 项，SHA-256 分别为 `e282878f5022d8f89d777ecf2cf2c08de3e74fd4b566d54bef1ac0c34ea6f816`、`8da9a21de5c4a5850f7e45e8fe0ebb6e6b522bfcfdb006ae393a84a1e4c12c3d`。工作区 `outputs/lccc_dsa_base_ab/audit_2026/tokenizer/tokenizer.json` 仅 8,192 项。在上述范围尚未找到能确认历史 13K 身份的规范 JSON。没有反序列化旧 pickle。缓存路径有时效，实验不依赖这些缓存。实际测量使用新拟合的独立词表，不能替换原检查点绑定的任何词表。

**拟新增与影响。** 只新增 `scripts/bench_tokenizer_zh.py`、`tests/test_bench_tokenizer_zh.py`、本文和独立 JSON 记录。以本地 LCCC 首分片的 train、val 分离建样，同一训练流重新拟合 13,000 与 32,768 项，复用项目编码和渲染，比较中文字节压缩率、平均长度、编码及解码、往返与监督语义。无新增包，不改训练调用者、模型、优化器、数据和已有评测。只在 CPU 运行，显式关闭 GPU。

**风险与验收。** 来源混用、重复样本、训练分片与验证分片相交、无声缩小词表、空输入、Unicode 损失、控制符被注入、监督掩码漂移、计时次序偏差与快照不兼容是本轮风险。按完整文档归一键去重、记录源和有序样本摘要、拒绝不足额词表、验证普通文本与流式字节还原、快照重建、角色与掩码、数字标点和混合文本，预热后重复计时并记录波动。测试真实模块入口和旧分词回归。保留原方案直到对照训练质量、恢复、硬件成本均具备证据。

## 2. 官方实现对照与选型

| 方案和源码位置 | 与本地差异 | 本轮处理 |
|---|---|---|
| [nanochat tokenizer.py](https://raw.githubusercontent.com/karpathy/nanochat/master/nanochat/tokenizer.py) 和 [rustbpe lib.rs](https://raw.githubusercontent.com/karpathy/rustbpe/master/src/lib.rs) | 同为正则划分、按字节学习相邻片段合并。上游数字按 1 至 2 位分段，本地每个数字单独切分并显式包含 Unicode 组合标记。本地把 ID 256–264 留给 9 个控制词，合并优先级整体平移，不能直接交换上游权重 | A，沿用本地方案，仅对照词表容量。上游动态源码供原理核对，运行版本以本地安装包记录为准 |
| [tiktoken core.py](https://raw.githubusercontent.com/openai/tiktoken/main/tiktoken/core.py) | 普通编码避开保留词语义，本地额外拒绝代理码点，增量 UTF-8 解码避免把跨 token 字节截断 | A，验证普通编码、批处理、增量解码及保留 ID 隔离 |
| [SentencePiece BPE](https://raw.githubusercontent.com/google/sentencepiece/master/src/bpe_model.cc)、[Unigram](https://raw.githubusercontent.com/google/sentencepiece/master/src/unigram_model.cc) | 前者按候选片段优先级合并，后者在候选路径上按分数求最优分割。替换需要明确归一化、空白、字节回退及未知词规则，再重新绑定词表 | F，本环境未安装 sentencepiece。未测吞吐、下游精度或收敛，不引入 |
| [BERT WordPiece](https://raw.githubusercontent.com/google-research/bert/master/tokenization.py) | 词内最长前缀贪心，未匹配时可能整词映成未知词，不能直接承担现有任意合法 Unicode 往返要求 | D，不能直接替换字节级实现 |
| [jieba 分词](https://raw.githubusercontent.com/fxsjy/jieba/master/jieba/__init__.py) | 词典构造候选词图再选择切分，属于预分词，不能单独替代字节编码。需要固化词典、版本、空白和边界策略 | F，本环境未安装 jieba。暂不增加词典依赖和跨语言边界差异 |

不同算法的速度、内存和训练稳定性尚无这里的可比数据。仅对以下两种容量进行本地测量。

## 3. 实测设计与复现

**PASS WITH LIMITATIONS。保留原配置和检查点。** 32K 在原始对话少用 1.78% token，相对 13K 的 CPU 编码速度差小于波动。两套词表的 Unicode、控制词和监督边界检查通过。未执行同预算 13K 对 32K 的模型训练，不能据此宣称语言模型质量上升。

- 新增 [独立实验模块](../scripts/bench_tokenizer_zh.py) 与 [离线回归](../tests/test_bench_tokenizer_zh.py)。只读本地 LCCC，不下载模型、不加载老 pickle、不发布检查点。进程内重新训练、规范 JSON 快照重建、验证并计时。输出为新建文件，已有目标会被明确拒绝。
- 环境为 Intel Core i5-12490F，WSL2 x86-64，Python 3.12.3，pyarrow 21.0.0，rustbpe 0.1.0，tiktoken 0.11.0，torch 2.9.1+cu128。GPU 禁用，无 CUDA 或 GPU 架构要求，不需新增编译步骤，需项目已有 Rust 扩展和 Python 依赖。Linux 已测，原生 Windows 未测。
- 同一物理机上独立启动两个进程，分别执行 6 轮。每轮从相同训练序列重新拟合两种词表，顺序交替。每次拟合后重建快照，预热 2 次完整验证集，再各计一次编码和解码。逐文档调用，不含磁盘 I/O 与渲染，计入 Python 列表和字符串构建。拟合计时只含 train_from_iterator。顺序取样，无随机数和种子。系统未锁频，未绑定核心。
- 第一轮每档逐项核对普通编码与单线程批量编码、原始 UTF-8 字节、一次解码、增量解码、特殊 ID 和序列化前后 ID。其余轮次核对同一快照 SHA 与完整往返。多轮核对使用真实 classify_lccc_turns 及 render_conversation，另按原始文本逐条构造期望边界和监督位。按角色保留完整问答，用户、BOS、角色开始标记不监督，助手正文及助手结束标记监督。
- 未引入替代分词器。关闭实验只需不调用本模块。训练和推理路径仍使用各自绑定的快照。

在项目根目录复测时使用新的输出名。原始证据见 [进程 1](benchmarks/tokenizer_zh_v1.json) 与 [进程 2](benchmarks/tokenizer_zh_v1_repeat.json)，分别包含逐次用时、摘要、版本和原始计数。

```bash
export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
export NANOCHAT_OFFLINE=1 HF_HUB_OFFLINE=1
out=$(mktemp -d)
python -m scripts.bench_tokenizer_zh --output "$out/first.json"
/usr/bin/time -v python -m scripts.bench_tokenizer_zh --output "$out/repeat.json"
python -m pytest -q --tb=short -rs -p no:cacheprovider tests/test_bench_tokenizer_zh.py tests/test_tokenizer.py tests/test_tok_train_provenance.py tests/test_chat_protocol.py
```

### 3.1 数据与词表身份

训练和验证各取 `data/dialogue/{train,val}/part-00000.parquet`，按源顺序取前 30,000 和 4,000 条合格对话，文件摘要读取前后必须一致。两个文件也与 `/mnt/d/data/nanochat/lccc_base` 对应首分片的 SHA 相同。训练文本共 2,352,296 个 Unicode 码点，验证 266,656 个。原文保留空白、换行和特殊字符，仅去重键采用 NFKC 及空白归一化。验证集同时排除与训练原文、训练完整问答前缀匹配的原文或完整问答前缀，且内部不重复。主实验没有跳过样本。未做语义近重复、逐句重叠或全库污染排查，首分片顺序样本不能代表所有中文语域。

| 对象 | SHA-256 |
|---|---|
| 训练文件 | `8c32dfe442e1da69f4b9fcac4405df9f18a052b450f6b521afd0f2111c36491e` |
| 训练流，含长度前缀 | `e77bab2deb422cb7cdaa17af54d541173a9a4bdc3a3968200dfdd081e5cd64cb` |
| 验证文件 | `7559f1d92775bffd4dfe1e93d0d1a22d7d0fa4c40715612cf71676c7e1f68b71` |
| 验证流，含长度前缀 | `6b7a9279d84baad609c332bee6aa117f6afe7f357962d96f23902f611ab4397c` |
| 13,000 快照，249,174 字节 | `796d7d32cfc194d6fb8d8bfd068464618f8c397f328dac84b1c1d265dac3cc7f` |
| 32,768 快照，687,954 字节 | `49fc0a17a87a3d8b1d251f9cfd56d51581c8fe921630cf76a7c409bb6a59421e` |
| 实验模块 | `5dec882b72c82f90ef421e82902889b6e4ab8a3295af247e9cde36bf910aa514` |

两档各 12 次拟合均达到精确词表规模且各自快照摘要不变。新训练的 13K 摘要与 [中文 Dense 基准](BENCHMARK_RESULTS.md) 所用 13K 相同，仅证明该次基准身份一致，不能证明与未知旧 13K 检查点兼容。

### 3.2 压缩与正确性

原验证集含 532,163 个 UTF-8 字节。字节压缩率按 1 − token 数 / UTF-8 字节数计算，基线为每字节一个 token。码点包含空白，非汉字数。token 减少率的分母为 13K 的 token 总量。

| 指标 | 13,000 | 32,768 |
|---|---:|---:|
| 原文 token 总数 | 145,568 | 142,975 |
| 每条平均 token | 36.392 | 35.744 |
| 每码点 token | 0.5459 | 0.5362 |
| UTF-8 字节/token | 3.6558 | 3.7221 |
| 相对逐字节减少 | 72.646% | 73.133% |
| 原文逐字节、流式和整段往返 | 4,000 / 4,000 | 4,000 / 4,000 |
| 完整对话 4,000 条共 10,138 条消息，渲染后平均 token | 37.822 | 37.225 |
| 渲染后总 token / 有效监督位置 | 151,286 / 62,099 | 148,901 / 61,208 |
| 多轮子集 755 条，至少两组问答，平均 token | 69.621 | 68.547 |
| 多轮子集总 token / 有效监督位置 | 52,564 / 23,331 | 51,753 / 22,989 |

额外探针均精确还原，包含 NUL、零宽字符、组合附标、扩展汉字、emoji 序列、换行、全角数、阿拉伯数字和 9 个控制词字面量。所有字面量均保持普通编码，不能注入控制 ID。分母为样例数，此处小样例只验边界。

| 探针 | 通过 / 总数（每档） | 13K token | 32K token |
|---|---:|---:|---:|
| 中文短句 | 3 / 3 | 38 | 34 |
| 中英文混合 | 3 / 3 | 82 | 78 |
| 数字、时间与金额 | 4 / 4 | 96 | 92 |
| 标点 | 3 / 3 | 69 | 65 |
| 特殊 Unicode | 5 / 5 | 132 | 132 |
| 控制词字面量 | 9 / 9 | 166 | 154 |
| 空串 | 1 / 1 | 0 | 0 |

### 3.3 中文空格敏感性

原验证集有 124,006 个 ASCII 空格。另做一次只在内存里的配对探针，仅删除相邻基本区、扩展 A 区汉字之间的 ASCII 空格，保留换行及中英间隔。先用转换后的训练键和原键排除交叉与重复，保留 3,993 对，合计删去 103,553 个空格。训练数据和主验证文件完全不变。两档在两种视图均精确还原对应输入。该视图不是清洗建议，空格本身可能携带语义。

| 同一组 3,993 条 | 原始字节 | 13K token | 32K token | 相对 13K 减少 |
|---|---:|---:|---:|---:|
| 原文 | 530,735 | 145,185 | 142,600 | 1.78% |
| 去汉字间空格 | 427,182 | 116,243 | 107,919 | 7.16% |

同一词表的结论对文本边界敏感。正式裁决需同时测自然书面语、未经分词的对话、数字和代码。以下为该附加探针的 WSL Python 复现代码。

```python
from pathlib import Path
import re
from scripts.bench_tokenizer_zh import sample, RustBPETokenizer, text_metrics, key
root = Path("data/dialogue")
train, _, keys, _ = sample(root / "train/part-00000.parquet", 30000)
val, _, _, _ = sample(root / "val/part-00000.parquet", 4000, keys)
between = re.compile(r"(?<=[\u3400-\u4dbf\u4e00-\u9fff]) +(?=[\u3400-\u4dbf\u4e00-\u9fff])")
seen = keys | {key(between.sub("", s)) for s in train}
paired, compact = [], []
for row in val:
    text = between.sub("", row)
    if key(text) not in seen:
        seen.add(key(text))
        paired.append(row)
        compact.append(text)
print("kept", len(compact), "removed", sum(map(len, paired)) - sum(map(len, compact)))
for size in (13000, 32768):
    tok = RustBPETokenizer.train_from_iterator(iter(train), size)
    for view in (paired, compact):
        print(size, text_metrics(tok, view))
```

### 3.4 CPU 性能

每档合并 12 次结果，显示均值 ± 样本标准差和 CV，百分比变化按 32K / 13K − 1 计算。对比不同词表时应同时查看相同原文字节的处理速度。

| 指标 | 13,000 | 32,768 | 变化 |
|---|---:|---:|---:|
| 拟合秒数 | 0.44211 ± 0.02375 (5.4%) | 0.48313 ± 0.04219 (8.7%) | +9.28% |
| 4,000 篇编码秒数 | 0.06032 ± 0.00543 (9.0%) | 0.05990 ± 0.00504 (8.4%) | -0.70% |
| 4,000 篇解码秒数 | 0.00569 ± 0.00037 (6.5%) | 0.00649 ± 0.00097 (14.9%) | +14.14% |
| 编码 token/s | 2429239 ± 193891 (8.0%) | 2400847 ± 179524 (7.5%) | -1.17% |
| 解码 token/s | 25692847 ± 1636169 (6.4%) | 22447407 ± 3096029 (13.8%) | -12.63% |
| 编码 MiB/s | 8.47 ± 0.68 (8.0%) | 8.52 ± 0.64 (7.5%) | +0.62% |
| 解码 MiB/s | 89.58 ± 5.70 (6.4%) | 79.68 ± 10.99 (13.8%) | -11.05% |

两次进程编码速度均值的领先方向不同。解码按字节计的 32K 均值较低，且该档波动较大。不能据此宣称更大词表更快。第二次进程实测总耗时 15.16 秒，用户态 13.40 秒，系统态 0.88 秒，平均 CPU 94%，峰值 RSS 1,029,272 KiB，包含项目依赖、源数据、两套词表和正确性校验。未将其拆算成独立词表显存。

模型开销可从 `nanochat/gpt.py:154,175–185,520` 估算。按 64 行补齐，13K 实际为 13,056 行，32K 为 32,768 行。独立嵌入与输出矩阵在宽度 256 时新增 10,092,544 个参数，若两者均为 FP32，仅权重增加 38.5 MiB。未含梯度、优化器、激活和更大的 logits，此为形状推算。两档实测显存、GPU 利用率、Loss、梯度、参数更新、训练稳定性、断点续训和能力差异均未由本实验验证。

## 4. 回归、限制与决定

**定向回归 130 项通过，0 失败、0 跳过，8.54 秒。** 新用例覆盖去重和尾轮裁剪、字段不一致、不可达到目标规模、不同源文件、计时轮数、完整入口、特殊字符往返和拒绝覆盖。旧测试覆盖真实训练入口采样身份、Unicode、特殊 ID、聊天渲染和非法快照。此处没有发现需要修改原有训练或编码实现的确认缺陷。

| 历史风险 | 检查与边界 |
|---|---|
| 数据、分词及身份 | 核对来源内容、有序流、去重、真实普通编码与控制 ID 隔离、稀有字节、分段解码及固定大小，已通过 |
| 检查点完整性 | 规范词表重建与 ID 一致性通过。未写或恢复模型权重，禁止仅按词表大小替换已有快照 |
| 监督、采样与上下文 | 对照真实渲染结果、助手正文和结束标记。无采样、长度截断和训练迭代，未验证下游能力 |
| CUDA、梯度、KV、分布式 | 独立 CPU 词表实验，无反传、模型缓存、异步设备复制或多 rank，未作相应硬件验收 |
| 性能与资源 | 交替顺序、重复拟合、记录标准差、CV 与进程开销。未锁频，不把速度差作为生产默认切换条件 |

**决策。** 独立实验可以复用，保留已固定的 Regex 13K 和原有 32K 入口各自行为。先按统一字节预算与统一训练算力两种条件复核验证 BPB、生成能力、显存和时间，再考虑是否调整某一新训练任务。不同词表下的每 token 交叉熵不能直接代表同一文本质量。
