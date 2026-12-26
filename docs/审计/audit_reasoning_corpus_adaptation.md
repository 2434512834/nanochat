# nanochat 四则运算语料接入审计

审计日期为 2026-12-15（北京时间）。本次只审计和设计。未改动源码、训练配置、原始语料和检查点，未生成正式数据集，未训练 Tokenizer、BASE 或 SFT。以下样例是文档中的协议草案。

**正式 Tokenizer、BASE、SFT 和自由生成可以复用。** 616 道题无法原样进入现有结构化推理入口。最小适配是增加数据编译和算术目标、补齐分阶段对照和评测验收，保留模型、聊天协议、现有加权 CE 及保存恢复机制。

## 1. 版本与核验范围

- 本地 Git 工作区审计前干净。通过 `git ls-remote` 核对，GitHub `main` 与本地都指向 `ae495b28cc9800dbc2de9b4f821b6a0e9d6f024f`。旧算术训练脚本已从该版本移除。
- 云端审计使用此前的 `/hy-tmp/nanochat-reasoning-20261215/v5` 源码快照。它没有 Git 元数据。核对了本次探针涉及的 GPT、Tokenizer、分区 Loss、协议、验证器和评估器的文件 SHA256。Windows 工作区的 CRLF 文件按 LF 归一化后与云端比较。
- 云端 Python 3.11.12、PyTorch 2.9.1+cu128、CUDA 12.8、驱动 580.76.05。GPU 是 RTX 5060 Ti，报告显存 16,311 MiB，PyTorch 报告支持 BF16。PyArrow 26.0.1、rustbpe 0.1.0、tiktoken 0.11.0、NumPy 2.2.5、pytest 8.4.2。实测范围为只读语料核算、模型构造与参数核对、评测协议探针。训练时显存、吞吐、收敛、精度和断点续训属于后续验收。

## 2. 原始语料

从用户提供的 8 个原始文件重新逐行读取。用独立整数运算和 `Fraction` 核算答案，另核对文件所属运算、表达式中的运算符和两个操作数、操作数类型和范围、字段集合、除零及负零。

| 原始文件 | 行数 | SHA256 |
|---|---:|---|
| positive_addition.jsonl | 100 | `2c1c61d10c87b4452458fa3faedbf52e5e178e55a381180a29ebcbea1e437566` |
| positive_subtraction.jsonl | 55 | `b3a44c5270b5b7175ec83fb358a290105cddca25e71e6c1ffd995ecf5088dd23` |
| positive_multiplication.jsonl | 100 | `d53d27d5e5b06f4b40bfa44b45bb98891efb62e5a76ab235680376957ff7adf1` |
| positive_division.jsonl | 32 | `994e4e1e997aba2e81ead0e3051e95627cc1a5b40fbe0a3f12b1ceae33e1b9ee` |
| negative_addition.jsonl | 100 | `82415be4b1d63a17f9b74dbafeb7af4704d6ea97b319b59581d6a6eb99b33aef` |
| negative_subtraction.jsonl | 100 | `e232103b1f26859d4ae2f32524469d99701093b783f306ef1e6e64c71cb4735e` |
| negative_multiplication.jsonl | 100 | `21be1a7df18dc6852bb41cea004637de3a135bdf130daccd0ea4d7537f95d8a4` |
| negative_division.jsonl | 32 | `f05948ebaeeb29795c5d9a88995886836e1d803f090c020f358c66b4c63a477e` |

619 条均通过核算。错误样本清单为空，缺字段、除零、非整数商和异常负零的计数均为 0。原始可见字段为 `id,title,type,input,operand_a,operand_b,answer`。619 条的中文均出现在标题中，题面是算式，缺少步骤、依赖和中文计划。

| 运算 | 原始 / 去重 | 两个正数 | 两个负数 | 至少一项为零 | 两个非零且异号 |
|---|---:|---:|---:|---:|---:|
| 加 | 200 / 199 | 81 | 81 | 37 | 0 |
| 减 | 155 / 154 | 45 | 81 | 28 | 0 |
| 乘 | 200 / 199 | 81 | 81 | 37 | 0 |
| 除 | 64 / 64 | 23 | 23 | 18 | 0 |

- 332 个不同原始 ID，重复的额外出现为 287 次。按 `(运算, 左操作数, 右操作数)` 去重只合并三道零算式，分别是 `0+0`、`0-0`、`0×0`。重新生成样本 ID，同时保留原文件名、原 ID 和行号。
- 正数减法表只覆盖左操作数不小于右操作数，缺少 45 道会得到负数的题。除法全部为同符号范围内的整除或零被除数，64 道中 18 道商为零。该组没有一般小数除法、非零异号组合、应用题或跨运算组合。
- 训练样本身份保留操作数顺序。泛化划分的题组另用数学等价键处理，加法和乘法的交换式与同题改写进入同一题组。减法和除法保留顺序。

## 3. 真实调用链与适配点

| 环节 | 现有入口和产物 | 审计判定 |
|---|---|---|
| 预训练文本 | `data.cli convert` 将中文源文本转换成 Parquet `text`，发布分片及清单 | 复用。原始算术 JSONL 另行编译进入 SFT，建议主实验的预训练使用普通中文文本。 |
| Tokenizer | `scripts.tok_train` 读取预训练 train 分片，保存快照、token 字节表和采样清单，`eval.tok_eval` 评估 | 复用。必须检查实际词表、往返和序列长度。 |
| BASE | `scripts.base_train` 消费同一预训练 Parquet，初始化 GPT，保存模型、优化器和元数据 | 复用。预测中文和算式属于普通自回归能力，可以读入数学文本，但主实验应将它作为可控的对照变量。 |
| 编译与发布 | `data/reasoning_corpus.py` 用现有任务生成事实、goal、typed messages，独立发布 dev 与封存 test | 增加算术输入适配。校验答案、teacher completion、身份和清单。训练目录只消费开发包。 |
| SFT | `scripts.chat_sft --reasoning-corpus` 经 admission、tokenizer chat 模板和 packer 进入正式 Loss。三组共享同一 BASE 和 Tokenizer | 复用。新增的是三种目标的发布及编排。普通 Parquet 的 `turns` 支持四则文本，但只提供普通助手监督，不能替代结构化分区实验。 |
| 控制运行 | `scripts.reasoning_run train/test` 固定 checkpoint 身份、同一套分区样本、曝光及解码设置 | 复用执行和验收原语。当前运行器的各臂只改变答案权重，分支之间要求曝光哈希相同，不能直接用于不同目标序列的 A/B/C。 |
| 自由生成 | `eval.reasoning_eval` 加载模型和它绑定的 Tokenizer，以用户题面调用 Engine，记录 raw token、生成终止和过程状态 | 复用。增加算术评分与指标，独立运行已见题诊断和封存泛化。 |

代码位置：[预训练流程和对照](../../scripts/reasoning_run.py#L195) · [语料行接收](../../data/reasoning_corpus.py#L441) · [结构化 SFT 入口](../../scripts/chat_sft.py#L170) · [自由生成](../../eval/reasoning_eval.py#L91)。

### Tokenizer 审计

正式实现为 byte-level BPE，词表配置包含 9 个特殊 token 和至少 256 个单字节项，合法下限 265。切分表达式有专门的数字和标点边界，中文可用 UTF-8 字节完整表示。数字、负号、中文标题被拆为多个 token 本身不构成错误。推理标题由 chat 模板渲染，区域标签由模板生成，不依赖新增同名特殊 token。分词器会记录实际词表和训练采样摘要，runner 对请求值与实际值要求严格相等。模型加载时使用绑定快照。 [Tokenizer](../../nanochat/tokenizer.py#L23) · [训练清单](../../scripts/tok_train.py#L378) · [Runner 检查](../../scripts/reasoning_run.py#L215)。

- 在云端只读打开既有的 13,000 词表快照。探针 `计算 -12.50 + 3 × 2 ÷ (-4)，【推导】` 编出 32 个 token，完整解码逐字符相同。数字分开编码，部分符号为多字节 token 序列。单独解码不完整字节产生的替换字符不会出现在完整往返结果里。该探针只验证已有快照与读码流程，新的语料词表仍要测覆盖和长度。
- 主实验用普通中文训练 Tokenizer 和 BASE。保留 math SFT 的归因，13,000 词表也有更充足的语料。首轮检查中文、数学符号和真实训练格式的覆盖。遇到分词粒度偏碎，优先测每道题的平均长度和 P95。
- 可另做数学感知分词器实验。只限定加入 math train 数据或与具体题号和解法无关的数学词汇文本。数学符号、中文术语、步骤 JSON 可能节省 token。若同时改变 BASE 文本与词表，将无法分辨二者的影响。比较时先固定 BASE 文本来源及样本政策，记录实际词表、文本采样、有效更新量和序列长度。独立泛化题和解答不进入 Tokenizer、BASE、SFT 或短测权重选择。

## 4. 四区 Loss 和验证器

现有 `plan、reasoning、verification、answer` 都可以记录 CE 并设置权重。消息 part 键为 `final`，Loss 区域名是 `answer`。标题、助手结束 token 和工具内容另有区域。用户、填充和无监督位置用忽略掩码处理。中间结果通常在 `reasoning` 的步骤 JSON 内，`verification` 是校验声明。任务书旧公式若要求每个区域独立平均再加权，和现有实现属于不同目标。

现有目标是 `Σ(wᵣ × 区域 CE 总和) / Σ(wᵣ × 有效区域 token 数)`，按整个梯度累计窗口以及所有 rank 的计数归一化，分布式系数补偿优化器的梯度平均。单区日志另用该区 token 数计算平均 CE。空区域没有贡献，全球空监督窗口会跳过。区域权重必须有限且为正。A 组用 final-only 样本控制监督内容，不能用权重 0 实现。90 个推理 token、10 个答案 token 时，答案权重 2 的归一化权重质量是 `20/110 = 18.18%`。建议记录区域目标数、配置权重、实际质量、CE、全局梯度范数和参数更新抽样。独立的区域梯度范数需要额外反向或诊断手段，本轮不纳入。 [模板](../../nanochat/chat_protocol.py#L189) · [分区计算](../../nanochat/supervised_loss.py#L20) · [累计窗口](../../scripts/chat_sft.py#L1956)。

现有 verifier 在事实和已完成步骤上计算 `add/sub/mul/extract_integer/reverse_digits`。它拒绝前向引用、重复步骤 ID、错误结果及无关旁支，并检查最终依赖能否得到目标。但 oracle 只接收 `addition/net_payment/digit_workflow` 等现有目标，算术通用减法、乘法 goal 以及除法并未接通。步骤必须逐行 JSON，且不超过 8 行。诸如“两个操作数异号”的自然语言句子进入推导段会判为不可解析。计划只参与结构解析，校验段是可选的单个 `ref/value` 声明。当前允许合法单步加法通过，不能用通过率推断模型执行了指定的两步或更长策略。 [目标 oracle](../../nanochat/reasoning/verifier.py#L87) · [逐步核验](../../nanochat/reasoning/verifier.py#L196) · [现有标题](../../nanochat/reasoning/protocol.py#L9)。

云端探针将一段明显错误的“divide”计划与正确的加法 JSON 步骤组合，同时省略校验段，评分返回 `process_status=correct`、`verification_status=not_applicable`、`reason_code=ok`。评估器在正常 EOS 时接受这类 `not_applicable` 状态。现状适用于可选段落协议，直接作为 C 组的严格完整指标会误计。 [完整分判定](../../eval/reasoning_eval.py#L57)。

## 5. 缺陷、风险和性能

P0 指阻止当前给定任务按声明入口运行，或可能破坏数据、模型。以下两项 P0 属于接入缺口，现有原生任务仍有各自的已实现路径。

| 级别 | 证据及触发条件 | 影响与处理 |
|---|---|---|
| P0 | [`_check_row`](../../data/reasoning_corpus.py#L441) 对自定义训练行要求事实、goal、身份、typed messages，非聊天样本需通过 [`_oracle`](../../nanochat/reasoning/verifier.py#L87) | 原始行或自定义通用算术目标直接输入会被拒绝。增加编译入口及限定整数四则的新 goal，继续走独立 oracle 和标准发布验收。 |
| P0 | [`_audit_splits`](../../data/reasoning_corpus.py#L324) 拒绝题组或规范化题面跨分片，[`train`](../../scripts/reasoning_run.py#L195) 还会检查预训练重合 | 直接复制 train 为 dev 会被拦截。正式 dev/test 继续隔离，已见题另作显式报告，从 train 读取题目且不影响选择器。若严格要求同题作为 SFT 内部验证损失，应单独设计诊断模式。 |
| P1 | [`_score_verified_steps`](../../nanochat/reasoning/verifier.py#L196) 与 [`_score_response`](../../eval/reasoning_eval.py#L57) 在计划错误或缺少校验时仍可能给完整成功 | 已在云端复核。算术 C 组要求计划类型、依赖、校验、正确答案和 EOS 全部通过。B、A 的不适用字段保持空值。 |
| P1 | [`_group_payload`](../../data/reasoning_corpus.py#L204) 对当前 addition 的 first/second 保持顺序，[预训练扫描](../../scripts/reasoning_run.py#L100) 只匹配规范化整篇文本 | 交换式、改写或嵌在长文中的题目可能跨阶段。适配按运算和操作数做组级检查，并检查模板与组合图签名，记录语料来源与预训练扫描覆盖。 |
| P1 | [现有对照循环](../../scripts/reasoning_run.py#L239) 固定同一份 SFT 语料，要求曝光哈希相等 | A/B/C 改变了目标串和 packing，现有 runner 无法按内容做三臂。新增薄编排，比较基础题组和曝光次数，并记录各臂实际监督 token 与不同的 packer 身份。 |
| P1 | [`_metrics`](../../eval/reasoning_eval.py#L135) 聚合整过程状态，[`_score_response`](../../eval/reasoning_eval.py#L57) 将无 EOS 的答案判失败 | 现有 JSON 能定位首个错误，但不能直接提供逐步分母和计划准确率。新增独立分数及终止前可解析答案字段，保留严格 EOS 口径。 |
| P2 | [运行器](../../scripts/reasoning_run.py#L247) 将 sparse LM head 容量设为 0，[SFT](../../scripts/chat_sft.py#L1956) 提供按容量启用和超量回退 | 普通密集词表投影也处理无监督位置。先量测有效监督比例、峰值、tokens/s，之后用同批数据对比 sparse/dense Loss 与梯度。当前无实测提速结论。 |
| P2 | [Runner](../../scripts/reasoning_run.py#L239) 短训每步保存，且多臂分别生成评估。[`check_pretrain_overlap`](../../scripts/reasoning_run.py#L100) 在 dev 与封存时分别扫描训练分片 | 量测检查点 I/O、逐题生成及扫描成本。每臂独立生成用于真实对照。已有 KV cache，未发现因每生成一 token 而重做完整前缀的证据。 |

BASE/SFT 有数据有效性、梯度与参数探针、优化器更新状态和断点校验。SFT 先收窗口并核对全量监督计数，再对每个 microbatch 前向和反向一次。该路径中没有找到重复反向的证据，FP16 重试属于失败恢复。BF16 的训练失衡、NaN/Inf、异常梯度、学习率、更新消失、显存峰值、Padding、KV cache 实际轨迹和重启一致性均待用适配后的真实样本验证。 [BASE 更新](../../scripts/base_train.py#L1818) · [SFT 更新](../../scripts/chat_sft.py#L2013) · [快照读回](../../scripts/reasoning_run.py#L127)。

## 6. 建议数据协议及十个样例

复用当前语料段落和 step 引用形式。编译输入含原始行号和文件 SHA，输出保留 `schema_version, sample_id, group_id, task, split, slice, source, template_family, graph_signature, prompt, facts, goal, output_mode, answer, messages`。新增的溯源字段由发布清单验证。计划含可验证的运算类型和有限规则标识，可附普通中文说明。推导每行是一个 `{id,op,inputs,result}`，引用只能来自题面事实或先前步骤。校验区引用最后一个推导值，并要求根据运算选择独立核验方式。整数除法先限定分母非零且余数为零。小数商要先指定精确有理数或明确舍入、精度与输出格式，再开版本扩展。

最小实现可为新 goal 增加 `abs`、`neg`、`div_exact`，沿用现有 add/sub/mul 与引用检查。对新运算按可信事实建立独立 oracle，并为规则生成允许的依赖骨架。对于要求多步的样本，校验关键中间步骤和依赖，拒绝答案常量、直接只写最终算式和无意义旁支。无需将 gold 中间结果放入 facts。既有任务保留其原有解析和终止规则。

下表是十个 C 组完整目标样例。每行均包含题面、计划、全部步骤、验证和最终答案。标题依次为 `【拆解】`、`【推导】`、`【校验】`、`【答案】`。表中简写 `a,b` 对应 `fact:a/fact:b`，`sN` 对应 `step:sN`。例如 `s1=abs(a)=8` 序列化为 `{"id":"s1","op":"abs","inputs":["fact:a"],"result":8}`。计划与校验分别按新 goal 的规范格式序列化。最后两列可独立核算。带星号的样例用于未来泛化设计，按题组留出。

| 题目 | 拆解 | 按顺序输出的全部推导 | 校验 | 答案 |
|---|---|---|---|---:|
| 计算 8 加 5，写出过程。 | 加法，同正取绝对值求和 | s1=abs(a)=8，s2=abs(b)=5，s3=add(s1,s2)=13 | s3−b=8 | 13 |
| 计算 -8 加 -5，写出过程。 | 加法，同负先求绝对值和，再恢复负号 | s1=abs(a)=8，s2=abs(b)=5，s3=add(s1,s2)=13，s4=neg(s3)=-13 | s4−b=-8 | -13 |
| 计算 8 加 -5，写出过程。* | 加法，异号比较绝对值并取差 | s1=abs(a)=8，s2=abs(b)=5，s3=sub(s1,s2)=3 | s3−b=8 | 3 |
| 计算 8 减 3，写出过程。 | 减法，先将右操作数取反，再做异号加法 | s1=neg(b)=-3，s2=abs(a)=8，s3=abs(s1)=3，s4=sub(s2,s3)=5 | s4+b=8 | 5 |
| 计算 -8 减 -3，写出过程。 | 减法，取反后做异号加法，结果跟随绝对值较大的一方 | s1=neg(b)=3，s2=abs(a)=8，s3=abs(s1)=3，s4=sub(s2,s3)=5，s5=neg(s4)=-5 | s5+b=-8 | -5 |
| 计算 3 乘 2，写出过程。 | 乘法，同号，绝对值相乘 | s1=abs(a)=3，s2=abs(b)=2，s3=mul(s1,s2)=6 | s3÷b=3，余数为 0 | 6 |
| 计算 -3 乘 -2，写出过程。 | 乘法，同负得正 | s1=abs(a)=3，s2=abs(b)=2，s3=mul(s1,s2)=6 | s3÷b=-3，余数为 0 | 6 |
| 计算 8 除以 2，写出过程。 | 整除，同号得正 | s1=abs(a)=8，s2=abs(b)=2，s3=div_exact(s1,s2)=4 | s3×b=8 | 4 |
| 计算 -8 除以 -2，写出过程。 | 整除，同负得正 | s1=abs(a)=8，s2=abs(b)=2，s3=div_exact(s1,s2)=4 | s3×b=-8 | 4 |
| 计算 -9 除以 3，写出过程。* | 整除，异号得负 | s1=abs(a)=9，s2=abs(b)=3，s3=div_exact(s1,s2)=3，s4=neg(s3)=-3 | s4×b=-9 | -3 |

A 组对同一道题使用 direct 模式及 `final` part。B 组使用 `reasoning/final`，C 组使用 `plan/reasoning/verification/final`。三个组共用同一题面内容，各自保留模式需要的简短输出指令。未覆盖扩展测试包括除零拒答、非整商、较大数位、符号与负括号、多题型组合。除零和不定式先用输入拒绝用例验收，训练何种拒答形式另定。

## 7. 配置、评测与实施

### 短程配置和资源

- 推荐参照现成 `runs/reasoning_smoke.yaml`。 `depth=2, aspect_ratio=64, head_dim=32, gqa-2, ffn_hidden_dim=384`。调用实际 `head_layout` 得到宽度 128、4Q/2KV。模型构造在云端核对为 **4,571,190 个参数**（词表 13,000，实际分配词表矩阵行数 13,056），保留 Dense、SwiGLU、Pre-Norm。4060 配置的训练词表为 32,768，默认 ReLU²。pilot 是更大的长期参考配置。 [短程配置](../../runs/reasoning_smoke.yaml) · [计算规则](../../nanochat/training_config.py#L32)。
- BF16、SDPA、单卡 microbatch 1、SFT 累计 2。以 1024 上下文作为保守估算，若完整渲染样本的训练与推理预算都通过 512 门限，可以改为 512。总 batch 必须按 `microbatch × context × 累计步数 × world_size` 设置。短程沿用已有 3 次 BASE 更新、每臂 2 次 SFT 更新做连通性检查。先保留入口的分组 LR 和宽度缩放，记录 checkpoint 的有效 LR 与参数更新幅度。后续能力实验固定预算和学习率计划。这个短程检查无法判定该语料的最优学习率或可达到的正确率。
- 4,571,190 个 FP32 参数约 17.4 MiB。长度 1024、batch 1 时，单份未分块的 13,000 维 FP32 logits 约 50.8 MiB。两项只用于估算量级。实际训练峰值还取决于梯度、优化器、工作区、编译和 packer，不能凭构造判定 16 GB 训练验收通过。按 P50/P95/max、样本保留数、有效监督比例和峰值显存选择 context 及稀疏投影容量。

### 自由生成和排行榜口径

每题只给用户问题，采用固定解码设置、工具关闭。记录输入哈希、checkpoint 和 tokenizer 身份、完整原始生成、终止原因和每步判定。分母使用该切片全部应答题或全部预期步骤，缺失步骤计失败，多余错误步骤单记。把以下指标分别报告：

- 答案、计划、首步、逐步、整题步骤、校验、数据依赖正确率。单独报告过程覆盖率，拒绝将不可解析过程从分母删除。
- 全链正确率要求本组所需内容、格式及 EOS。A 组只考答案，过程指标为空。各组共享的主要比较指标为答案正确率，B/C 之间另报同口径过程分。
- 终止前可解析答案、正常 EOS、长度截断、格式合规、3-gram 重复率及重复产生循环的样本比例分别记录。保留答案与过程的四个联合格，并将步骤缺失、过程正确但未结束单列。
- 已见题从训练分片只读评测，标为复现。未见题测试按数学等价组、题面模板、符号或运算图隔离，封存后不参与选择。相同基准分别跑 BASE 和 SFT，可以描述这次 SFT 前后变化。专项 SFT 对原有中文能力的影响须用独立通用集检查。

### 最小改动和顺序

1. 复用 `data/reasoning_corpus.py` 的发布与验证原语，新增独立算术导入模块。先汇总八份来源，审计唯一题组、同义题泄漏和已见题/封存声明，再编译 A/B/C 三套目标。未经批准不扩充原 616 题。
2. 在 `nanochat/reasoning/verifier.py` 增加新算术目标、有限运算规则和依赖验证。沿用 `protocol.py` 的标题、typed parts 和区域名。在 `scripts/reasoning_eval.py` 增加新目标的条件评分和已见题诊断入口，保留其他任务的可选字段行为。
3. 优先用薄编排调用 `scripts.tok_train`、`eval.tok_eval`、`scripts.base_train`、`scripts.chat_sft`、`eval.reasoning_eval`。仅执行一次 Tokenizer 和 BASE。SFT 三臂使用同一 BASE、Tokenizer、种子、优化器策略与预算，各自保存 admission 身份和检查点。仅当已有 runner 要作为统一入口时，再给 `scripts/reasoning_run.py` 加内容臂编排，同样复用其完成状态与有限性校验。
4. 先做表格与计划/步骤/依赖/答案的正反例验收，再做 tokenizer 完整往返、长度和掩码检查。最后用短步数验证 loss 和梯度有限、更新发生、每臂完整保留监督、检查点可读。再比较连续两步与一步后恢复到第二步的权重、优化器、sampler 游标、区域计数和下一批数据。出具逐题生成及审计结果后再决定长训。

### 最终判定

- **可直接用**：Tokenizer 的训练、评测与快照绑定，BASE、SFT 核心，chat/区域协议，现有权重 CE、Engine、checkpoint 与封存的基础机制。无需修改 `nanochat/gpt.py`、`nanochat/tokenizer.py`、`nanochat/chat_protocol.py`、`nanochat/supervised_loss.py`、`scripts/base_train.py` 或 `scripts/chat_sft.py` 以实现首版结构化算术接入。
- **需适配**：算术导入和溯源、去重和发布、整数目标与过程证据验证、内容 A/B/C 编排、已见题与封存的独立口径、严格 C 组和逐步统计。四区各自平均后加权属于独立的 Loss 变更决策。
- **待验证**：新训练语料的词表实际大小、中文及公式长度、训练峰值、吞吐、梯度与权重更新、断点一致性、同题复现和未见题泛化。现有只读结果支持进入适配设计评审。
