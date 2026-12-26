# 196 条文字 LLM 项目对照与评测数据隔离优化

本文记录第一轮数据隔离工作。后续可查阅[逐行依据与处理结论](llm_project_evidence.md)和[训练吞吐、评测与回归报告](llm_project_validation.md)。

**PASS WITH LIMITATIONS**　已修复固定评测和严格选模对训练输入覆盖不一致的问题。多轮扫描在本机小样本上加快。没有测得训练吞吐或模型能力变化。

## 结论与使用

最直接的借鉴来自第 94 行 [Open-Instruct 的数据去污染说明](https://github.com/allenai/open-instruct/blob/main/decontamination/README.md)。上游按字段查找文本或 n-gram 重叠，并支持评测集逐题追踪。本地沿用字符片段倒排索引，增加规范化全文包含判断，无需下载向量模型或部署检索服务。第 82 行 Tülu 3 与该项目相关。第 43 行 [DCLM](https://github.com/mlfoundations/dclm) 的数据对照思路适合后续比较语料选择，当前只固定样本做扫描对照。

在现有 `python -m eval.fixed_eval` 命令上追加以下选项即可报告含完整题目的训练长文。

```bash
--near-overlap-jsonl train.jsonl --near-overlap-min-contained-chars 12 --near-overlap-action report
```

- 12 是演示值，按 NFKC、大小写折叠、仅保留字母数字后的字符数计算，必须至少为片段宽度。默认不开启包含检测。原有完整相等和 Jaccard 检测仍生效，包括短题。开启后，符合长度且在同一文本内连续出现的完整题记为 1 分。命中也可能是相同片段集合，不能据分数推断逐字复制。
- 建议先复核通用指令、代码、公式和短句的误报。需要阻断时改成 `--near-overlap-action error`，模型加载前拒绝命中，不删除训练样本。近似匹配只读显式传入的 JSONL。精确指纹清单仍由 `python -m eval.strict RUN_DIR inventory INPUT...` 独立生成，支持 JSONL 和 Parquet。
- 开启扫描的报告升级到 `nfkc-casefold-alnum-char-jaccard-v2`。版本、片段宽度、阈值、最小长度及输入 SHA256 纳入协议。跨版本配对评测需要用相同配置重跑。旧的冻结结果不自动更新。混合字段的严格选模应在新目录重建候选和清单。
- 相似度检查不覆盖语义改写、纯标点问题、跨轮拼接或未提供的数据。数据按字段解释，`text` 是整份文档，可能包括回复。结构化消息只读 user，`turns` 约定从用户开始交替。空白或错误类型的字段可能使旧数据被拒绝，缺省和 null 字段可由其他有效字段补足。

## 修改前记录和调用链

基线为 main@2771ac156d5a7d8de09b9da28bcf20c1e6e1974d，本地 github/main 左右差异 0/0。Windows Git 初始有 56 项修改、2 项删除、141 项未跟踪，含尚在进行的训练、GPU 和审计工作。本次修改的既有文件开始时干净。未修改原表、既有实验或历史检查点。参考仓库回归规范、根目录调用链和测试记录、历史优化审计、docs/llm_training_audit 的差距与路线图，按工作树核对。

| 问题与风险 | 根因和复现 | 本次处理 | 回归证据 |
|---|---|---|---|
| P1 漏排训练题 | 同一行含消息、提示、文档和轮次时，阶段探针只登记 1 个，独立清单登记 4 个。近似扫描又优先取 prompt | eval/training_text.py 的 training_texts 共用提取范围，按原清单顺序逐项登记。保留 prompt_key 算法 | 混合输入 JSONL 和 Parquet 的 5 个指纹顺序相同，新增轮次命中时阻断选模 |
| P1 错误输入被判为干净 | 普通 JSON 解析保留最后一个同名键，溢出数字也能通过。只含助手回复的行可产生零个指纹 | 复用 parse_training_row，拒绝重复键、非有限数和无可查文本行，报告文件与位置 | 非法样本、未发布正式清单、修复重试 |
| P2 长文漏检 | 整题在长文内，全文并集增大导致 Jaccard 低于 0.8 | 自选最小长度，先筛全部片段，再确认连续包含 | 长文、乱序片段、全角、阈值边界及真实 CLI |
| P3 多轮重复计算 | 历史问题在每个后续用例重新建索引 | 按规范化问题建一次索引，保留全部关联 ID 和最高分首次位置 | 49 次出现对应 19 个唯一问题，原有命中和行号保持一致 |

1. `eval.fixed_eval → eval.fixed_eval.main → eval.near_overlap.scan_near_overlap → training_texts / _scores → _gather_failure → 加载检查点 → fingerprint_protocol → Engine → 报告`。增加一个可选参数，保留原分数门槛和原始字节哈希。
2. `scripts.training_cycle.run_cycle → audit_stage_splits → eval.strict.training_hashes → _jsonl_keys → _row_keys → training_texts → prompt_key → training_candidates.json → select / check_split → final`。影响严格模式下纳入排除集的用户问题与文档，可能改变可被选中的候选。未修改训练读样和权重更新。
3. `eval.strict.main inventory → inventory_keys → JSONL 或 Parquet → _row_keys → training.sha256`。沿用锁和临时清单替换，失败时不发布正式文件。测试位于 tests/test_near_overlap.py 和 tests/test_strict_evaluation.py。

## 验证结果

WSL Linux，Python 3.12.3，PyTorch 2.9.1+cu128，CUDA 12.8，pytest 8.4.2，i5-12490F，单张 RTX 4060 Ti。原三个评测测试文件 26 项通过。扩大范围时 LCCC 测试因缺 ijson 失败，在 WSL 临时目录安装项目依赖 ijson 3.6.0 后重跑，最终 **85 通过，0 失败，0 跳过，74.71 秒**。未修改项目依赖或长期环境。

```bash
source ~/.venvs/nanochat-fa2-cu128/bin/activate
export OMP_NUM_THREADS=2
deps=$(mktemp -d)
uv pip install --target "$deps" ijson==3.6.0
PYTHONPATH="$deps" python -m pytest -q tests/test_near_overlap.py tests/test_fixed_eval.py tests/test_eval_protocol.py tests/test_capability_matrix.py tests/test_strict_evaluation.py tests/test_strict_run.py tests/test_run_matrix.py tests/test_text_integrity.py tests/test_training_cycle.py data/tests/test_quality_provenance.py --tb=short
python -m compileall -q eval/{training_text,near_overlap,fixed_eval,strict}.py
```

- 独立枚举对照使用随机种子 817、100 题、144 个训练文本。宽度 2/4/12，门槛 0.1/0.8/1，包含长度关闭/等于宽度/16。27 组的命中、最高分和行号完全一致。关闭包含检测时另与 HEAD 对照 9 组合法单字段输入。
- 实际运行 `python -m eval.fixed_eval`，临时 Rust BPE 和随机初始化单层 GPT，宽度 32、上下文 128、FP32、CUDA SDPA、生成 2 token。同一检查点分别不扫描、仅 Jaccard、再启用 12 字符包含判断。三次原始生成相同，协议摘要各异。后两次长文命中由 0 变 1。只验证调用链和一致性，不据此推断回答质量。
- `python -m eval.strict ... inventory` 真实入口生成 4 个混合字段指纹。另测两进程 Gloo 同读文件，单 rank 输入重复键时两个进程都收到 rank 1 错误。该项直接调用扫描与错误汇总函数。训练周期测试使用替身，未运行全阶段训练。
- Windows Git diff --check 通过。WSL Git 默认对既有 CRLF 文件报行尾空白，设置 core.whitespace=cr-at-eol 后检查通过，未做全文件行尾转换。

### CPU 扫描 A/B

取 eval/zh_multiturn_dev_v1.jsonl 的 19 个末轮用户问题，按顺序各写一条 text 记录，整组重复 200 次，UTF-8 JSONL 共 3,800 行。SHA256 为 `6553df188893ceee5ba09625aa2f53b2c02192597d424f854a3fefbd38e85bb4`。同进程轮换 HEAD、当前默认、当前包含 12 字符三种实现，预热一轮后取 9 轮中位数，包含建索引和文件读取。宽度 4、阈值 0.8。CPU 时间与墙钟比约为一个核的 100%。

| 题集 | HEAD 时间 / 行每秒 | 当前默认时间 / 行每秒 | 开启包含时间 / 行每秒 | 默认吞吐变化 |
|---|---:|---:|---:|---:|
| 原始多轮 | 42.66 ms / 89,080 | 35.43 ms / 107,268 | 36.16 ms / 105,085 | +20.4% |
| 只取末轮 | 37.39 ms / 101,642 | 37.61 ms / 101,026 | 35.84 ms / 106,014 | −0.6% |

只有重复历史明显的样本显示收益。单轮差异较小，没有证明单轮加速。以上为本机短时 CPU 扫描，未测大规模实际语料、峰值内存、GPU 利用率或训练 token/s。

### 九类历史风险

| 类别 | 适用范围和结果 |
|---|---|
| CUDA 与异步 | 扫描在 CPU 上完成，未改流或缓冲区。单卡入口通过，未验跨卡 |
| 数值 | 阈值、非法数、短文本和片段分母已测。训练浮点路径未改 |
| 训练正确性 | 严格选模探针和冻结流程已测。未改 loss、梯度、梯度范数、更新、优化器与 RNG，未实测训练轨迹 |
| 采样与上下文 | 同模型短生成一致，未改采样和上下文策略 |
| KV 与注意力 | 单卡 SDPA 运行，未改缓存、注意力内核或连续批处理 |
| 检查点与恢复 | 临时检查点保存加载、清单失败重试与冻结验证通过。未做精确续训 |
| 数据与分词 | 严格解析、字段覆盖、字节摘要、JSONL 与 Parquet、分段消息和代理项已测。语义近重复未验 |
| 分布式 | Gloo 双进程失败传播通过，未验多卡 NCCL 与多机 |
| 性能与代码质量 | 默认多轮提速，单轮略降。共享提取函数消除两处字段优先级差异，无新增运行依赖 |

## 逐项对照

按工作表“开源训练项目”第 2–197 行原序，共 196 条，保留重复系列。原表有 77 个单元格链接，部分与项目名错位，例如 B2 写 nanoGPT 却指向 Qwen4。以下按名称重新匹配公开页面。链接类型区分仓库或项目页、代表模型卡、论文与官方说明。部分页面通过检索摘要核对。系列选取代表版本，未下载或执行每个仓库，未核实每个规格、星数、日期、许可或是否开放完整训练数据。最后一列是本仓库的工程判断，只有上文列明的改动经过本地验证。

| 行 | 项目与来源 | 资料 | 对照点 | 本地处理或仍需满足的条件 |
|---:|---|---|---|---|
| 2 | [nanoGPT](https://github.com/karpathy/nanoGPT) | 项目 | 小型 GPT 训练与采样 | 本地已有末位投影，避免重复修改 generate |
| 3 | [nanochat](https://github.com/karpathy/nanochat) | 项目 | 端到端训练和评测 | 已有 BASE 到对话入口，保留本地恢复协议 |
| 4 | [llm.c](https://github.com/karpathy/llm.c) | 项目 | C/CUDA 训练参照 | 适合做逐步数值对照，移植内核需另验混合精度 |
| 5 | [MiniMind](https://github.com/jingyaogong/minimind) | 项目 | 小模型全流程 | 可作为中文低预算对照，需统一分词和训练量 |
| 6 | [Steel-LLM](https://github.com/zhanshijinwat/Steel-LLM) | 项目 | 中文预训练数据 | 建议用同一保留集比较清洗前后覆盖率 |
| 7 | [GPT-NeoX](https://github.com/EleutherAI/gpt-neox) | 项目 | 自回归模型并行 | 多卡才有意义，需验证分片与恢复 |
| 8 | [Megatron-LM](https://github.com/NVIDIA/Megatron-LM) | 项目 | 张量和流水线并行 | 本机无法测跨卡通信和气泡 |
| 9 | [TorchTitan](https://github.com/pytorch/torchtitan) | 项目 | 小配置调试训练 | 复用小配置跑实际入口，本次验证启发 |
| 10 | [OLMo / OLMo-core](https://github.com/allenai/OLMo-core) | 项目 | 训练组件与配置 | 分阶段配置已有，暂不引入第二套状态格式 |
| 11 | [nanotron](https://github.com/huggingface/nanotron) | 项目 | 三维并行训练 | 需同规模集群验收通信开销 |
| 12 | [Cerebras-GPT](https://huggingface.co/papers/2304.03208) | 论文 | 计算预算与模型规模 | 固定计算量后再比较模型宽深 |
| 13 | [BLOOM](https://huggingface.co/bigscience/bloom) | 模型卡 | 多语言基座 | 先分语言统计每字节损失，不能直接比较词表损失 |
| 14 | [Pythia](https://github.com/EleutherAI/pythia) | 项目 | 训练轨迹对照 | 按已消费样本对齐检查点，沿用现有暴露审计 |
| 15 | [OpenLM](https://github.com/mlfoundations/open_lm) | 项目 | 中等规模预训练 | 候选数据应匹配相同有效 token 预算 |
| 16 | [LLM Foundry](https://github.com/mosaicml/llm-foundry) | 项目 | 数据转换和训练 | 保留本地 Parquet 身份绑定，避免双份转换 |
| 17 | [DeepSpeed](https://github.com/deepspeedai/DeepSpeed) | 项目 | ZeRO 分片 | 需多卡验证梯度缺失和保存恢复 |
| 18 | [Transformers + Trainer](https://github.com/huggingface/transformers) | 项目 | 训练接口与损失 | 仓库已有扁平词表交叉熵选项，不重复改写 |
| 19 | [TRL](https://github.com/huggingface/trl) | 项目 | 偏好和强化学习 | 已有 DPO，新增目标需要配对质量实测 |
| 20 | [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) | 项目 | 多模型微调模板 | 模板替换会改变监督边界，先验证掩码 |
| 21 | [Axolotl](https://github.com/axolotl-ai-cloud/axolotl) | 项目 | 微调配置 | 样本打包需核对跨文档注意力隔离 |
| 22 | [LitGPT](https://github.com/Lightning-AI/litgpt) | 项目 | 小模型训练配方 | 可作低显存吞吐参照，先统一精度 |
| 23 | [T5](https://github.com/google-research/text-to-text-transfer-transformer) | 项目 | 文本到文本任务混合 | 编码器解码器目标不直接套入因果训练 |
| 24 | [mT5](https://github.com/google-research/multilingual-t5) | 项目 | 多语种任务 | 语言温度重采样需要来源级验证 |
| 25 | [BERT](https://github.com/google-research/bert) | 项目 | 双向掩码建模 | 会改变因果可见性 |
| 26 | [UL2](https://github.com/google-research/google-research/tree/master/ul2) | 项目 | 混合去噪目标 | 需单独验证特殊标记与生成一致性 |
| 27 | [OPT / metaseq](https://github.com/facebookresearch/metaseq) | 项目 | 大规模训练 | 旧框架状态与本地优化器不通用 |
| 28 | [Llama Recipes](https://github.com/meta-llama/llama-cookbook) | 项目 | 微调示例 | 先验证对话模板与结束标记 |
| 29 | [MobileLLM](https://github.com/facebookresearch/MobileLLM) | 项目 | 小参数模型结构 | 深窄网络需重训并对比单步延迟 |
| 30 | [GPT-Neo](https://github.com/EleutherAI/gpt-neo) | 项目 | GPT 并行实现 | 已有因果注意力，保留现有后端 |
| 31 | [GPT-J-6B](https://github.com/kingoflolz/mesh-transformer-jax) | 项目 | JAX 模型并行 | 设备栈不同，暂不迁移 |
| 32 | [The Pile / Pythia Training Stack](https://github.com/EleutherAI/the-pile) | 项目 | 多来源语料 | 建议按来源拆解现有暴露统计 |
| 33 | [SantaCoder](https://huggingface.co/bigcode/gpt_bigcode-santacoder) | 模型卡 | 代码补全 | 标点有语义，当前自然语言扫描不可直接作为代码去污 |
| 34 | [StarCoder / StarCoder2](https://github.com/bigcode-project/starcoder2) | 项目 | 代码生成与补全 | 需单独验证填空目标与上下文边界 |
| 35 | [CodeGen](https://github.com/salesforce/CodeGen) | 项目 | 程序生成 | 应增加可执行测试后再比较语料 |
| 36 | [CodeT5 / CodeT5+](https://github.com/salesforce/CodeT5) | 项目 | 代码理解与生成 | 先区分编码和生成任务 |
| 37 | [MPT](https://github.com/mosaicml/llm-foundry) | 项目 | Foundry 中的 MPT 训练 | 位置编码改动会影响已有权重 |
| 38 | [RedPajama-INCITE](https://huggingface.co/togethercomputer/RedPajama-INCITE-Base-3B-v1) | 模型卡 | 开放语料基座 | 对照训练需匹配去重与数据配比 |
| 39 | [OpenLLaMA](https://github.com/openlm-research/open_llama) | 项目 | 开放复现 | 分词器不同，需固定原始数据再比较 |
| 40 | [TinyLlama](https://github.com/jzhang38/TinyLlama) | 项目 | 小模型长训练 | 先比较不同 token 预算下的保留集曲线 |
| 41 | [SmolLM / SmolLM2](https://github.com/huggingface/smollm) | 项目 | 轻量模型系列 | 适合按阶段消融数据混合，分版本见后列 |
| 42 | [OLMo 2](https://allenai.org/olmo2) | 官方说明 | 阶段化预训练 | 退火阶段需要独立保留集防遗忘 |
| 43 | [DCLM](https://github.com/mlfoundations/dclm) | 项目 | 数据筛选实验 | 采用固定评测集对照方法，未更改训练配比 |
| 44 | [InternEvo](https://github.com/InternLM/InternEvo) | 项目 | 分布式训练与注意力 | 需多卡测吞吐和恢复 |
| 45 | [InternLM / InternLM2](https://github.com/InternLM/InternLM) | 项目 | 多代中文模型 | 按版本固定提示模板，避免混用结果 |
| 46 | [CPM-Bee](https://github.com/OpenBMB/CPM-Bee) | 项目 | 双语结构化模板 | 需验证角色标记与监督范围 |
| 47 | [CPM-Ant](https://github.com/OpenBMB/CPM-Live) | 项目 | 公开训练过程 | 可借鉴按阶段检查日志，现有日志已覆盖部分 |
| 48 | [ChatGLM3](https://github.com/THUDM/ChatGLM3) | 项目 | 双语对话 | 角色及工具模板和本地协议不一致 |
| 49 | [FlagAI](https://github.com/FlagAI-Open/FlagAI) | 项目 | 多任务训练框架 | 改框架会重复训练入口 |
| 50 | [ms-swift](https://github.com/modelscope/ms-swift) | 项目 | 多模型后训练命令 | 可做外部对照，需锁定工具版本 |
| 51 | [RWKV-LM](https://github.com/BlinkDL/RWKV-LM) | 项目 | 递归语言模型 | 需要不同的跨段状态和反向传播 |
| 52 | [Mamba](https://github.com/state-spaces/mamba) | 项目 | 状态空间模型 | 需要新内核与缓存恢复验证 |
| 53 | [TorchScale / RetNet](https://github.com/microsoft/torchscale) | 项目 | 保留机制 | 并行与递归模式等价性尚未验证 |
| 54 | [xLSTM](https://github.com/NX-AI/xlstm) | 项目 | 循环语言模型 | 需独立训练方能比较长期记忆 |
| 55 | [NeMo Framework](https://github.com/NVIDIA-NeMo/NeMo) | 项目 | 规模化训练组件 | 缺少同规模通信环境 |
| 56 | [Megatron-Bridge](https://github.com/NVIDIA-NeMo/Megatron-Bridge) | 项目 | 跨框架模型转换 | 先验证往返权重和优化器状态 |
| 57 | [BGE / BGE-M3](https://huggingface.co/BAAI/bge-m3) | 模型卡 | 稠密与稀疏检索 | 可补语义疑似项，需标注集校准阈值 |
| 58 | [E5 / multilingual-E5](https://github.com/microsoft/unilm/tree/master/e5) | 项目 | 查询与文档编码 | 前缀差异需单独校准 |
| 59 | [GTE](https://huggingface.co/thenlper/gte-large) | 模型卡 | 句向量检索 | 英文相似度不能直接作中文删除阈值 |
| 60 | [Jina Embeddings v2 / v3](https://huggingface.co/jinaai/jina-embeddings-v3) | 模型卡 | 任务化嵌入 | 需冻结任务模式和模型版本 |
| 61 | [ColBERT / ColBERTv2](https://github.com/stanford-futuredata/ColBERT) | 项目 | 后期交互检索 | 逐 token 索引的空间成本待测 |
| 62 | [MiniCPM5](https://github.com/OpenBMB/MiniCPM) | 项目 | 端侧小模型 | 对照需求是同硬件首字延迟和保留集质量 |
| 63 | [MiniCPM4 / MiniCPM4.1](https://huggingface.co/openbmb/MiniCPM4-8B) | 模型卡 | 小模型基座 | 长文本能力需独立分长度验证 |
| 64 | [SteptronOss](https://github.com/stepfun-ai/SteptronOss) | 项目 | 模块化训练与验证 | 保留现有阶段入口，避免重复调度 |
| 65 | [Qwen3-Embedding / Qwen3-Reranker](https://github.com/QwenLM/Qwen3-Embedding) | 项目 | 向量检索与重排 | 先做候选召回，再人工标注误报 |
| 66 | [TRL / Open-R1](https://github.com/huggingface/open-r1) | 项目 | 推理训练复现 | 奖励需能验证中间过程 |
| 67 | [Sentence Transformers](https://github.com/huggingface/sentence-transformers) | 项目 | 句向量与重排库 | 当前扫描不新增模型下载依赖 |
| 68 | [M3E](https://huggingface.co/moka-ai/m3e-base) | 模型卡 | 中文向量模型 | 可用于改写召回，需中文负样本 |
| 69 | [BCE Embedding / BCE Reranker](https://github.com/netease-youdao/BCEmbedding) | 项目 | 双语检索与重排 | 分开评估召回与重排的误删率 |
| 70 | [Conan-Embedding](https://huggingface.co/TencentBAC/Conan-embedding-v1) | 模型卡 | 中文语义匹配 | 通用模板会导致误报，先标注难负样本 |
| 71 | [NV-Embed](https://huggingface.co/nvidia/NV-Embed-v2) | 模型卡 | 指令嵌入 | 语义扫描需要额外显存和本地权重 |
| 72 | [Arctic-Embed](https://github.com/Snowflake-Labs/arctic-embed) | 项目 | 检索嵌入 | 检索效果不能直接代表重复率 |
| 73 | [BGE-en-icl / BGE-Multilingual-Gemma2](https://huggingface.co/BAAI/bge-en-icl) | 模型卡 | 上下文示例检索 | 示例变化会改变相似度分布 |
| 74 | [Jina-ColBERT-v2](https://huggingface.co/jinaai/jina-colbert-v2) | 模型卡 | 多语种后期交互 | 逐词匹配需额外索引预算 |
| 75 | [PEFT](https://github.com/huggingface/peft) | 项目 | 参数高效微调 | 适配器需支持独立保存和合并等价验证 |
| 76 | [Accelerate](https://github.com/huggingface/accelerate) | 项目 | 多设备启动 | 现有启动器已管理 rank，避免双重初始化 |
| 77 | [DeepSpeed-Chat](https://github.com/deepspeedai/DeepSpeedExamples/tree/master/applications/DeepSpeed-Chat) | 项目 | 强化学习流水线 | 需要独立验证奖励和策略切换 |
| 78 | [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF) | 项目 | 分布式采样与训练 | 单卡无法验收多服务资源调度 |
| 79 | [verl](https://github.com/verl-project/verl) | 项目 | 策略与推理协作 | 异步策略版本滞后需单独度量 |
| 80 | [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) | 项目 | 教学式分步实现 | 适合小尺寸数值参照，保留生产代码 |
| 81 | [Marin](https://github.com/marin-community/marin) | 项目 | 可复现实验 | 数据、模型、配置需要联合记录 |
| 82 | [Tülu 3](https://huggingface.co/allenai/Llama-3.1-Tulu-3-8B) | 模型卡 | 偏好与可验证奖励 | 采用相关 Open-Instruct 去污染思路，见 94 |
| 83 | [torchtune](https://github.com/pytorch/torchtune) | 项目 | 单机微调配方 | 需同模型比较峰值显存和更新量 |
| 84 | [MLX-LM](https://github.com/ml-explore/mlx-lm) | 项目 | Apple 设备推理微调 | 当前为 WSL CUDA |
| 85 | [ColossalAI](https://github.com/hpcaitech/ColossalAI) | 项目 | 分片和并行 | 缺同拓扑对照环境 |
| 86 | [OpenAssistant](https://github.com/LAION-AI/Open-Assistant) | 项目 | 多轮助手数据 | 用户问题独立核对，助手答案不作用户提示 |
| 87 | [OpenEuroLLM](https://github.com/OpenEuroLLM) | 项目 | 多语种项目及评测框架 | 跨语言迁移先按语言分桶 |
| 88 | [Apertus](https://huggingface.co/swiss-ai/Apertus-v1.5-8B-base/blob/main/README.md) | 模型卡 | 开放多语基座 | 按阶段绑定数据版本，避免混用修订版 |
| 89 | [prime-rl](https://github.com/PrimeIntellect-ai/prime-rl) | 项目 | 智能体强化学习 | 独立环境和策略版本管理待验证 |
| 90 | [SkyRL](https://github.com/NovaSky-AI/SkyRL) | 项目 | 多轮强化学习 | 需要轨迹级奖励与终止条件对照 |
| 91 | [NeMo-RL](https://github.com/NVIDIA-NeMo/RL) | 项目 | 规模化强化学习 | 需要独立生成资源验证调度收益 |
| 92 | [Alignment Handbook](https://github.com/huggingface/alignment-handbook) | 项目 | 继续预训练与偏好配方 | 单独比较各阶段遗忘，不套用超参 |
| 93 | [Stanford Alpaca](https://github.com/tatsu-lab/stanford_alpaca) | 项目 | 指令微调 | 指令与输入拼接需专用格式转换 |
| 94 | [Open-Instruct](https://github.com/allenai/open-instruct/blob/main/decontamination/README.md) | 项目 | 训练集去污染 | 落地多字段检查、显式长文包含检测和严格选模指纹 |
| 95 | [Happy-LLM](https://github.com/datawhalechina/happy-llm) | 项目 | 中文教学流程 | 已有训练入口，作为学习参照 |
| 96 | [PaddleNLP](https://github.com/PaddlePaddle/PaddleNLP) | 项目 | 多模型训练套件 | 需跨框架数值对齐 |
| 97 | [Lingua](https://github.com/facebookresearch/lingua) | 项目 | 轻量训练应用 | 已有模块化入口，暂不另建配置体系 |
| 98 | [MaxText](https://github.com/AI-Hypercomputer/maxtext) | 项目 | JAX 规模训练 | 当前无法验证 TPU 分片 |
| 99 | [Levanter](https://github.com/stanford-crfm/levanter) | 项目 | 可复现实验和命名轴 | 需迁移计算栈，保留 PyTorch 实现 |
| 100 | [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) | 项目 | 限时训练优化 | 同损失目标与同硬件下才可判定速度收益 |
| 101 | [Chinese-LLaMA-Alpaca](https://github.com/ymcui/Chinese-LLaMA-Alpaca) | 项目 | 中文词表与适配器 | 扩词表需重验分词器和嵌入兼容性 |
| 102 | [QLoRA](https://github.com/artidoro/qlora) | 项目 | 量化低秩微调 | 量化误差和优化器内存需要配对实测 |
| 103 | [OpenELM](https://huggingface.co/apple/OpenELM-1_1B-Instruct) | 模型卡 | 逐层宽度分配 | 会改变各层权重形状，需要重训 |
| 104 | [FastChat / Vicuna Training](https://github.com/lm-sys/FastChat) | 项目 | 对话训练与服务 | 需验证角色标签和多轮掩码 |
| 105 | [Alpaca-LoRA](https://github.com/tloen/alpaca-lora) | 项目 | 低成本指令微调 | 需先有可合并的适配器格式 |
| 106 | [AReaL](https://github.com/areal-project/AReaL) | 项目 | 异步强化学习 | 采样延迟引入离策略误差 |
| 107 | [slime](https://github.com/THUDM/slime) | 项目 | 训练与生成解耦 | 需验证每批 rollout 的权重版本 |
| 108 | [ROLL](https://github.com/alibaba/ROLL) | 项目 | 强化学习调度 | 需实测采样和更新的资源竞争 |
| 109 | [DAPO](https://github.com/BytedTsinghua-SIA/DAPO) | 项目 | 动态采样与裁剪 | 全同奖励组的有效样本预算需重算 |
| 110 | [DPO（Direct Preference Optimization）](https://github.com/eric-mitchell/direct-preference-optimization) | 项目 | 参考模型偏好优化 | 已有 DPO，保留本地参考差分计算 |
| 111 | [MiniLLM](https://github.com/microsoft/LMOps/tree/main/minillm) | 项目 | 生成式知识蒸馏 | 改变散度目标需对照学生生成分布 |
| 112 | [MiniPLM](https://arxiv.org/abs/2410.17215) | 论文 | 预训练数据选择 | 需教师评分成本与等预算对照 |
| 113 | [Agent Lightning](https://github.com/microsoft/agent-lightning) | 项目 | 智能体轨迹与奖励 | 要求可靠的步骤归因 |
| 114 | [Baichuan2](https://github.com/baichuan-inc/Baichuan2) | 项目 | 中文基座评测 | 优先保证中文题目隔离后再衡量能力 |
| 115 | [Dolly 2.0](https://github.com/databrickslabs/dolly) | 项目 | 指令数据 | 需按指令和上下文构造一致的输入 |
| 116 | [H2O LLM Studio](https://github.com/h2oai/h2o-llmstudio) | 项目 | 微调配置与指标 | 保留已有冻结评测协议 |
| 117 | [Ludwig](https://github.com/ludwig-ai/ludwig) | 项目 | 声明式训练配置 | 重复配置体系增加兼容成本 |
| 118 | [trlX](https://github.com/CarperAI/trlx) | 项目 | 奖励函数训练 | 需先校准奖励分布 |
| 119 | [Amber](https://huggingface.co/LLM360/Amber) | 模型卡 | 开放训练轨迹 | 对齐样本位置后再分析中间检查点 |
| 120 | [Self-LLM](https://github.com/datawhalechina/self-llm) | 项目 | 中文微调教程 | 可作模板排查参照，避免直接迁移环境 |
| 121 | [OLMo 3](https://huggingface.co/allenai/Olmo-3-1025-7B) | 模型卡 | 开放基础模型 | 对比同阶段保留集，见 166 的大规格 |
| 122 | [SmolLM3](https://huggingface.co/HuggingFaceTB/SmolLM3-3B) | 模型卡 | 轻量推理模型 | 分离思考与直接回答预算，见 167 |
| 123 | [YuLan-Mini](https://github.com/RUC-GSAI/YuLan-Mini) | 项目 | 小规模数据高效训练 | 需分阶段评估重复暴露的收益 |
| 124 | [Lucie-7B](https://github.com/OpenLLM-France/Lucie-Training) | 项目 | 法语继续预训练 | 可对照中文领域适应中的遗忘 |
| 125 | [Instella](https://huggingface.co/amd/Instella-3B) | 模型卡 | 开放小模型 | 先匹配训练量和评测口径 |
| 126 | [Moxin-LLM](https://github.com/moxin-org/Moxin-LLM) | 项目 | 开放复现与评估 | 按阶段分离基座与对齐收益 |
| 127 | [Poro-34B](https://huggingface.co/LumiOpen/Poro-34B) | 模型卡 | 芬英及代码混训 | 按语言和代码分别评估压缩率 |
| 128 | [OpenChatKit](https://github.com/togethercomputer/OpenChatKit) | 项目 | 对话模型训练 | 指令模板转换需验证用户和助手边界 |
| 129 | [Open-Reasoner-Zero](https://github.com/Open-Reasoner-Zero/Open-Reasoner-Zero) | 项目 | 从基座做推理强化学习 | 先核验奖励是否可外部验证 |
| 130 | [Skywork-OR1](https://github.com/SkyworkAI/Skywork-OR1) | 项目 | 数学推理评估 | 固定采样次数与回答长度比较 |
| 131 | [T5X](https://github.com/google-research/t5x) | 项目 | JAX 训练与数据处理 | 恢复格式不兼容 |
| 132 | [Oumi](https://github.com/oumi-ai/oumi) | 项目 | 整合式训练框架 | 已有本地训练和评测入口 |
| 133 | [NeMo-Aligner](https://github.com/NVIDIA/NeMo-Aligner) | 项目 | 分布式对齐 | 依赖额外并行栈 |
| 134 | [K2-Horizon](https://huggingface.co/IFM/K2-Horizon-0.9B) | 模型卡 | 开放阶段模型 | 可用相邻检查点比较学习进度 |
| 135 | [OLMo-Hybrid-7B](https://github.com/allenai/OLMo-core/blob/main/src/scripts/official/OLMo-hybrid/README.md) | 项目 | 混合序列结构 | 需验证分块状态和长文本衰减 |
| 136 | [DBRX](https://www.databricks.com/blog/introducing-dbrx-new-state-art-open-llm) | 官方说明 | 细粒度混合专家 | 本地已有混合专家模块，需统一激活参数量后对照 |
| 137 | [ART（Agent Reinforcement Trainer）](https://github.com/OpenPipe/ART) | 项目 | 多步智能体训练 | 需要独立可复现的交互环境 |
| 138 | [RLinf](https://github.com/RLinf/RLinf) | 项目 | 强化学习基础设施 | 需先确认纯文本负载的调度开销 |
| 139 | [Tunix](https://github.com/google/tunix) | 项目 | 轻量化后训练 | JAX 与本地 CUDA 路径不同 |
| 140 | [SEA-LION v1](https://huggingface.co/aisingapore/sea-lion-7b) | 模型卡 | 东南亚语言基座 | 需本地语种保留集才能衡量迁移 |
| 141 | [mistral-finetune](https://github.com/mistralai/mistral-finetune) | 项目 | 模型微调与数据格式 | 消息格式校验可借鉴，保持本地分词协议 |
| 142 | [NeMo AutoModel](https://github.com/NVIDIA-NeMo/Automodel) | 项目 | PyTorch 分布式训练 | 需验证分片权重导入与本地恢复协议 |
| 143 | [FinGPT](https://github.com/AI4Finance-Foundation/FinGPT) | 项目 | 金融领域适应 | 时序数据须另按时间隔离 |
| 144 | [OpenChat](https://github.com/imoneoi/openchat) | 项目 | 条件化对话学习 | 来源条件可能引入标签捷径 |
| 145 | [AlpacaFarm](https://github.com/tatsu-lab/alpaca_farm) | 项目 | 偏好评估模拟 | 需独立人工偏好集校准 |
| 146 | [Instruction Pre-Training / InstructLM](https://github.com/microsoft/LMOps/tree/main/instruction_pretrain) | 项目 | 指令式预训练 | 合成题应先排除保留集重叠 |
| 147 | [LLM-jp / llm-jp-pretrain-scripts](https://github.com/llm-jp/llm-jp-pretrain-scripts) | 项目 | 日语预训练脚本 | 先检验语言特定的切分开销 |
| 148 | [fairseq2](https://github.com/facebookresearch/fairseq2) | 项目 | 序列建模与采样 | 已有 Engine，切换需验证采样边界 |
| 149 | [Qwen（Qwen1 / Qwen2 系列）](https://github.com/QwenLM/Qwen) | 项目 | 早期中文系列 | 模型代际模板不可混用 |
| 150 | [LMFlow](https://github.com/OptimalScale/LMFlow) | 项目 | 模块化微调 | 避免第二套训练状态管理 |
| 151 | [Firefly](https://github.com/yangjianxin1/Firefly) | 项目 | 中文多模型微调 | 模板互转先检查监督标记位置 |
| 152 | [FlagEmbedding](https://github.com/FlagOpen/FlagEmbedding) | 项目 | 向量检索与重排 | 和 57 同属检索方向，暂不新增权重 |
| 153 | [Soup](https://github.com/MakazhanAlpamys/Soup) | 项目 | 配置化微调与分层装载 | 可能增加主机传输，先测端到端耗时 |
| 154 | [MedicalGPT](https://github.com/shibing624/MedicalGPT) | 项目 | 领域继续训练与对齐 | 须单独评估通用能力遗忘 |
| 155 | [PaddleFormers](https://github.com/PaddlePaddle/PaddleFormers) | 项目 | 多模型开发框架 | 后端迁移成本未测 |
| 156 | [EasyLM](https://github.com/young-geng/EasyLM) | 项目 | JAX 训练与推理 | 缺少跨后端等价验证 |
| 157 | [Train LLM from Scratch](https://github.com/FareedKhan-dev/train-llm-from-scratch) | 项目 | 小模型教学样例 | 本次使用小模型实测入口，未引入教学实现 |
| 158 | [BELLE](https://github.com/LianjiaTech/BELLE) | 项目 | 中文指令数据 | 合成指令可能改写保留题，需语义复核 |
| 159 | [Fengshenbang-LM（封神榜）](https://github.com/IDEA-CCNL/Fengshenbang-LM) | 项目 | 中文多任务预训练 | 需区分编码和生成的目标差异 |
| 160 | [Llama-Chinese](https://github.com/LlamaChinese/Llama-Chinese) | 项目 | 社区训练资料 | 具体参数需回到原始实现核验 |
| 161 | [Salamandra](https://github.com/langtech-bsc/salamandra) | 项目 | 多语预训练脚本 | 按语种控制数据重复采样 |
| 162 | [Bielik（ALLaMo 训练项目）](https://github.com/chrisociepa/allamo) | 项目 | 轻量自回归训练 | 可做小批次基线，现有框架已有对照入口 |
| 163 | [K2-V2](https://github.com/llm360/k2v2_train) | 项目 | 预训练至微调分阶段脚本 | 本地已有阶段分离，需验证各阶段数据隔离 |
| 164 | [minGPT](https://github.com/karpathy/minGPT) | 项目 | 基础 GPT 对照 | 适合教学和小张量验证，不替换生产路径 |
| 165 | [MiniCPM5（1B / 2B）](https://huggingface.co/openbmb/MiniCPM5-1B) | 模型卡 | 1B 模型卡 | 同 62，另测低显存小规格，未逐权重运行 |
| 166 | [OLMo 3（7B / 32B）](https://huggingface.co/allenai/Olmo-3-1125-32B) | 模型卡 | 32B 基座卡 | 同 121，规模差异不能直接移用学习率 |
| 167 | [SmolLM3（3B）](https://huggingface.co/HuggingFaceTB/SmolLM3-3B) | 模型卡 | 3B 模型卡 | 同 122，保留独立评测版本 |
| 168 | [Qwen3（0.6B–235B）](https://github.com/QwenLM/Qwen3) | 项目 | 多尺寸推理系列 | 既有模板需核验思考开关和长度 |
| 169 | [InternLM3（8B）](https://huggingface.co/internlm/internlm3-8b-instruct) | 模型卡 | 8B 对话模型 | 单独测试中文多轮提示 |
| 170 | [OLMo 2（7B / 13B / 32B）](https://huggingface.co/allenai/OLMo-2-0325-32B) | 模型卡 | 32B 基座卡 | 同 42，按规模重新标定退火配比 |
| 171 | [Llama 3.3（70B）](https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct) | 模型卡 | 70B 指令模型 | 可作外部教师候选，未做教师质量评估 |
| 172 | [SmolLM2（135M / 360M / 1.7B）](https://huggingface.co/HuggingFaceTB/SmolLM2-360M) | 模型卡 | 360M 基座卡 | 同 41，适合等预算小模型对照 |
| 173 | [Llama 3.2 Text（1B / 3B）](https://huggingface.co/meta-llama/Llama-3.2-1B) | 模型卡 | 1B 基座卡 | 需匹配词表和实际 token 数 |
| 174 | [Qwen2.5（0.5B–72B）](https://huggingface.co/Qwen/Qwen2.5-7B) | 模型卡 | 7B 基座卡 | 适合作中文基座参照，不能混用指令模型结果 |
| 175 | [MiniCPM3（4B）](https://huggingface.co/openbmb/MiniCPM3-4B) | 模型卡 | 4B 模型卡 | 小模型长文上下文需独立验证 |
| 176 | [Llama 3.1（8B / 70B / 405B）](https://huggingface.co/meta-llama/Meta-Llama-3.1-8B) | 模型卡 | 8B 基座卡 | 分长度核验长上下文行为 |
| 177 | [Mistral-Nemo（12B）](https://huggingface.co/mistralai/Mistral-Nemo-Base-2407) | 模型卡 | 12B 文本模型 | 词表差异会改变有效训练量 |
| 178 | [InternLM2.5（1.8B / 7B / 20B）](https://huggingface.co/internlm/internlm2_5-7b) | 模型卡 | 7B 模型卡 | 同 45，单列版本保持结果可追溯 |
| 179 | [SmolLM（135M / 360M / 1.7B）](https://huggingface.co/HuggingFaceTB/SmolLM-360M) | 模型卡 | 360M 模型卡 | 可与 172 对比，但需同一套测试题 |
| 180 | [Qwen2](https://huggingface.co/Qwen/Qwen2-7B) | 模型卡 | 7B 基座卡 | 按版本固定词表和特殊标记 |
| 181 | [Mistral 7B v0.3](https://huggingface.co/mistralai/Mistral-7B-v0.3) | 模型卡 | 扩展词表版本 | 不能直接复用旧嵌入矩阵 |
| 182 | [Llama 3](https://huggingface.co/meta-llama/Meta-Llama-3-8B) | 模型卡 | 8B 基座卡 | 区分基座与后续对话版的提示协议 |
| 183 | [Mixtral 8x22B](https://huggingface.co/mistralai/Mixtral-8x22B-v0.1) | 模型卡 | 稀疏专家模型 | 需同激活预算与负载均衡对照 |
| 184 | [StarCoder2（3B / 7B / 15B）](https://huggingface.co/bigcode/starcoder2-3b) | 模型卡 | 3B 代码模型 | 同 34，需保留符号语义的代码评测 |
| 185 | [Qwen1.5](https://qwenlm.github.io/blog/qwen1.5/) | 官方说明 | 过渡版本 | 对比新旧 tokenizer 的中文序列长度 |
| 186 | [OLMo（1B / 7B / 13B）](https://huggingface.co/allenai/OLMo-7B) | 模型卡 | 7B 基座卡 | 同 10，固定训练数据版本再比较 |
| 187 | [InternLM2](https://huggingface.co/internlm/internlm2-7b) | 模型卡 | 第二代中文模型 | 同 45，独立核对上下文长度 |
| 188 | [Mixtral 8x7B](https://huggingface.co/mistralai/Mixtral-8x7B-v0.1) | 模型卡 | 稀疏专家模型 | 需测实际路由分布和显存 |
| 189 | [InternLM（初代 7B / 20B）](https://huggingface.co/internlm/internlm-7b) | 模型卡 | 初代 7B 模型 | 仅作历史基座参照 |
| 190 | [Qwen1](https://github.com/QwenLM/qwen) | 项目 | 初代 Qwen | 同 149，保留原始模板版本 |
| 191 | [Llama 2](https://huggingface.co/meta-llama/Llama-2-7b-hf) | 模型卡 | 7B 基座卡 | 当前分词器与历史权重不兼容 |
| 192 | [StarCoder（15.5B）](https://github.com/bigcode-project/starcoder) | 项目 | 代码补全与微调 | 按仓库隔离样本，避免同源代码污染 |
| 193 | [Qwen4-35B-A3B](https://github.com/QwenLM/Qwen4) | 项目 | 新一代模型仓库 | 本地已有教师入口，需匹配权重与渲染版本 |
| 194 | [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) | 模型卡 | Flash 模型卡 | 需独立实测教师输出质量和时延 |
| 195 | [Qwen3.8（27B / Flash-Next）](https://huggingface.co/Qwen/Qwen3.8-27B) | 模型卡 | 27B 模型卡 | 仅核对代表版本，未跑 Flash 变体 |
| 196 | [Qwen3.6（27B）](https://huggingface.co/Qwen/Qwen3.6-27B) | 模型卡 | 27B 模型卡 | 长推理与直答应使用独立预算 |
| 197 | [Qwen3.5（4B / 9B / 27B）](https://huggingface.co/Qwen/Qwen3.5-4B) | 模型卡 | 4B 模型卡 | 只比较文本路径，不引入视觉组件 |
