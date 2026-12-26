# nanochat 对话协议升级实施方案（审核版）

审查对象为用户提供的 16 节任务书。项目基线为本地 `main` 的 `e91ed923bfffe254354332b55889ac31350c66fa`。本版以“首个正式训练尚未启动”为实施前提，覆盖新协议的接口、文件、切换方式和测试。已存在的实验产物能否停用，由项目负责人确认。

## 1. 审查结论

任务书的目标正确。严格校验、普通文本与控制 ID 分离、监督 Mask、完整回答截断、协议与续训绑定，都应保留。独立 System、Thinking 和结构化工具调用会改变模型实际收到的序列，因此应作为一次**新聊天协议切换**。沿用 Dense 模型结构、BPE 规则、已有特殊 ID、训练数据与分布式流程，使用新运行目录验证。

| 优先级 | 原任务书需要修正的地方 | 本方案的决定 |
| --- | --- | --- |
| 必改 | 独立角色、Thinking 和通用工具的控制边界没有确定。直接往当前特殊 Token 表加项会平移已有 learned merge ID。 | 新控制 ID 追加到词表末尾。保留每个原始 merge ID 和既有特殊 ID。默认 13,000 词表扩到 13,009，仍使用 13,056 行的模型填充维度。 |
| 必改 | 现有 completion 通过丢弃最后一条 Assistant 取题目。GSM8K 拆成多条 Assistant 和 Tool 后，照用这个规则会让答案之前的参考步骤进入 prompt。 | 适配器显式交付 prompt 历史与参考轨迹，训练、RL、评测共用边界规则。新增参考内容变更不影响 prompt 的回归。 |
| 必改 | “不需要兼容旧 checkpoint”覆盖范围过大。项目仍有 Base checkpoint、快照和已有训练工具。 | 停用旧聊天 SFT/RL 续训入口，保留 Base 的现有读取、续训和文件校验。旧记录保留。新 SFT 从匹配新版 tokenizer 的 Base 开始。 |
| 必改 | 只按 `assistant_end` 找截断点会把中途等待工具的轨迹视为完整。现有 RL 也专门按 `eos/bos/length` 和逐 Token 采样掩码计数。 | 用共享状态机识别完整逻辑轮。生成结果同时保留业务状态、实际终止 ID 和逐 Token 来源，统一更新 SFT、RL 与评测消费者。 |
| 必改 | SFT 当前在数据与恢复配置全面验证前就恢复 optimizer。RL 的固定策略探针也在 optimizer 之后才核对。 | 把阶段协议、数据、配置、探针和所有 rank 状态的前置校验完成后再恢复 optimizer、packer 和 RNG。 |
| 必改 | 三个 SHA 强制写进每个 checkpoint，且要求运行时只凭 SHA 发现任意源码语义变动。 | 按产出阶段绑定实际消费的协议。声明式规则用于稳定身份，冻结样例用于发现实现漂移。评测另有评分和题集版本。 |
| 必改 | `cooperative_stop` 无法单独保证坏数据时不同 rank 同步退出。生产入口的进程组初始化目前只覆盖 CUDA/NCCL。 | 复用 SFT/RL 已有的异常汇总和决策流程。双 CPU/Gloo 验证共享数据与状态路径，多卡端到端按现有 NCCL 入口验证。 |
| 建议 | `EncodeSegment` 的 `kind`、`allow_special`、`role` 和 `source` 容易重复表达或互相冲突。 | 用两种内部片段分别表示普通文本和控制标记。`trainable` 独立。输入位置和 Token 来源各保存自己的信息。 |

[当前特殊 ID 与分配](../../nanochat/tokenizer.py#L130)、[completion 边界](../../nanochat/tokenizer.py#L473)、[RL rollout 目标](../../scripts/chat_rl_rollout.py#L6)、[SFT optimizer 恢复](../../scripts/chat_sft.py#L466)、[RL 固定探针](../../scripts/chat_rl.py#L604)、[分布式初始化](../../nanochat/common.py#L307)。

## 2. 本次切换范围与待审核决定

| 待审核项 | 建议决定 |
| --- | --- |
| 词表 | 在现有快照尾部追加 9 个控制 ID，按当前主配置验收。沿用相同 BPE 分词和旧 ID。自定义词表若追加后跨过模型当前的 64 行填充边界，先报告参数规模影响，再决定是否用于新正式训练。 |
| 历史运行 | 停用旧聊天 checkpoint 的新代码推理与续训入口。原数据、Base 兼容代码与旧运行目录保留，旧聊天实验可使用其原代码和环境复现。新的 Base/SFT/RL 使用同一新 tokenizer 和独立 `NANOCHAT_BASE_DIR`。 |
| Thinking | 默认 `standard` 监督步骤和答案，显式提供 `reasoning_off` 和 `final_only`。是否提高质量由未来冻结数据实验决定。 |
| 工具 | 首发支持多调用数据及有序结果，运行期只接现有离线 calculator。预留 `tool_call` 暂停与经校验的结果续接接口。 |
| CLI 历史 | 只把完整回复提交到后续模型上下文。截断或格式错误的内容仍可在终端看到，并记录真实结束原因。 |
| 分布式验收 | CPU 单进程跑完整训练小样本。CPU/Gloo 用两进程测试校验和退出，CUDA 单卡和多卡走生产入口。CPU DDP 生产启动支持单列改造。 |

协议升级后旧运行仍可用于回退。源码、词表、训练缓存和 checkpoint 应作为一组回退。审批未采用词表扩展时，第一批可交付字段预检、来源报告和当前协议的身份校验，独立边界另开评审。

## 3. 目标数据流和接口

```text
Base 数据 ───────────────────────────→ 普通 BPE / 现有 Base loader

对话原始记录 → 数据源适配器 → Canonical Conversation → 共享状态校验
                                  ├─ 完整监督轨迹 → 片段 → Token ID / Mask / 区间 → SFT
                                  └─ 明确的生成历史 → 相同片段编码 → Prompt → Engine
                                                                                 ↓
                                                 训练和评测引用 ← GenerationResult → CLI 历史
```

| 对外入口 | 输入与产出 |
| --- | --- |
| `render_conversation` | 合法的完整监督会话，返回 `ids`、等长 `loss_mask`、可选区间和协议身份。 |
| `render_for_completion` | 已经截取的历史。首答以当前 User 结尾，工具续答以该组全部结果结尾。编码器在合法边界补 `assistant_start`，无空 Assistant 占位消息。 |
| `render_next_turn` | 上一次已提交的结构化历史和完整原始 Token，另传本次 User。校验历史协议和结尾，使用同一个 renderer 只编码新增 User 与 Assistant 起始标记。 |
| `render_complete_assistant_prefix` | 给定完整训练会话及包含预测位的总容量，返回最大的完整逻辑轮前缀、裁去 Token 数和可选区间。首轮放不下时返回结构化拒收原因。 |

新代码使用明确的 `prompt_messages` 和 `reference`。对于 GSM8K、MMLU、ARC、HumanEval 和固定题集，自由生成只收到 `prompt_messages`。对要求从已知工具结果继续的专项题，题集显式提供仅至该边界的历史，评测设置记录该模式。训练、生成和评测通过同一 BPE 片段规则建立一致性，参考答案只进入训练目标和评分。

## 4. Schema、适配器及数据预检

新增 `nanochat/chat_schema.py`，依赖 Python 数据类型，处理类型、字段与逻辑轮状态。数据源适配器在原始数据仍完整时识别字段，再生成规范记录。SFT、CLI 和评测使用同一规范入口。训练数据集可返回 `prompt_messages` 和独立的 `reference`，SFT 从完整消息读取监督轨迹。

| 规范类型 | 首发契约 |
| --- | --- |
| `system` | 前置角色，可连续出现，每条单独编码，内容为非空字符串。 |
| `user` | 发起新逻辑轮，内容为非空字符串。CLI 单独规范化命令判断，原输入字节保留给编码器。 |
| `assistant` | 有序 `parts`，支持 `text`、`reasoning`、`final_answer`、`tool_call`。同一逻辑轮最多一个 `final_answer`，它是最终 Assistant 消息中的最后正文。调用片段为本条 Assistant 的后缀，可成组出现。 |
| `tool` | 一条消息承载一个 `tool_result`，含 `tool_call_id`、`tool_name`、`content` 、`status=ok/error`。只有待处理调用的对应结果能进入历史。 |
| 来源与元数据 | 记录样本 ID、split、源文件或 shard、行号、原始消息/片段下标、原始内容摘要。只有 `metadata` 承载显式约定的非语义附加字段。 |

- `tool_call` 需要 `tool_name`、`tool_call_id` 和 JSON 对象 `arguments`。首个工具为 `calculator`，只接受 `expression` 字符串，沿用现有计算器限制。调用 ID 在整段会话唯一，结果 ID 严格对应既有调用，成功和失败结果均占一个位置。结果按调用顺序接收，拒绝重复、漏项、参数类型错误、未注册工具及重名字段。一条 Assistant 发出一组后，收齐对应结果才能继续 Assistant 正文或结束逻辑轮。
- 以命名适配器接收 OpenAI 风格的文本/函数调用子集。保留 `tool_calls[].id` 与 `role=tool` 中的结果引用，对 `function.arguments` 显式做一次 JSON 对象解析。`reasoning_content` 扩展字段经适配器明确映射。仅在确有调用时允许外部 Assistant 的 `content=null`。角色 `developer`、多模态内容、未声明的消息 `name`、顶层工具定义或其它语义字段必须由适配器消费或报错。字符串邮编等值保持原类型。
- 精确复制、提取、代码任务保留大小写、空格、制表符、换行和 Unicode 原值。全空或纯空白样本按现有有效数据规则拒收，显式精确复制任务可标注非空的纯空白答案。控制 Token 的字面串全程按用户文本处理。异常记录稳定错误码、字段路径和样本位置。
- LCCC 继续读 `turns: list<string>`，保留其独立的原始轮清理和尾部孤立 User 统计，并从已有列读取 `sample_id`、`source_file`、`source_position`、`raw_sha256`。若早期数据没有源记录摘要，记录摘要不可用，另保留源文件指纹和行位置。新结构化数据要在 `data/data_auditor` 的有损文本投影之前完成语义检查。
- `tasks/gsm8k.py` 将文本步骤、计算器调用、结果和最终数字转换为规范多消息，保留原始参考。`####` 继续作为 GSM8K 原始数据中的严格答案提取规则。新生成评分只从已完整结束的 `final_answer` 解析一个完整有限十进制数，和参考值用同口径比较。MMLU/ARC 保持选项与标签映射，HumanEval 保持代码内容和原评测入口。SmolTalk、可验证任务、LCCC 和固定评测都显式声明适配器。
- 预检提供拟新增命令 `python -m scripts.chat_data_preflight`，沿用 SFT 的 `--sft-dataset-path`、`--verifiable-task-dir` 和内置任务选择，支持 `--split` 和 `--output`，默认为训练和开发集。它复用数据集构造、规范化与 train/dev 划分，按 rank 分片流式扫描，报告数据身份、适配器版本、接收和拒收数、长度分布及有限条错误定位。报告在数据、适配器及有效校验配置匹配时可复用。训练仍用相同验证和边界规则。schema 错误由 SFT 汇总后停止。已有合法长样本的裁剪和无监督目标的过滤继续分原因计数。
- DDP 中各 rank 捕获本地异常，先汇总状态和有界错误摘要，再共同进入下一次训练更新或退出。复用 `chat_sft.py` 的 loader 状态汇总、RL 的 `raise_if_rank_failed`，以及 `cooperative_stop` 的用户停止信号。数据错误只保留上一个已提交边界的有效 checkpoint。

[现有 packer 拒收](../../scripts/chat_sft_core.py#L358)、[SFT 各 rank 的 loader 错误汇总](../../scripts/chat_sft.py#L1613)、[GSM8K 的轨迹与参考答案读取](../../eval/gsm8k.py#L53)、[LCCC 读取字段](../../tasks/lccc.py#L25)、[Parquet 源哈希写入](../../data/parquet/convert_to_parquet.py#L375)。

## 5. 控制词表和模型可见序列

当前固定注册表使用字节 ID `0–255`、特殊 ID `256–264`、learned merges `265` 起。新增 `registry v2` 使用已经验证的原词表大小 `V`，依次在 `V` 到 `V+8` 注册以下标记。快照记录原词表大小、注册表版本和最终映射。控制 ID 在同一词表快照内固定。可配置词表大小意味着不同快照的新增 ID 可以不同。

| 用途 | 新注册标记 |
| --- | --- |
| System | `<\|system_start\|>`、`<\|system_end\|>` |
| Thinking | `<\|reasoning_start\|>`、`<\|reasoning_end\|>` |
| Final | `<\|final_start\|>`，沿用 `<\|assistant_end\|>` 结束最后一条 Assistant |
| 结构化工具调用 | `<\|tool_call_start\|>`、`<\|tool_call_end\|>` |
| 外部工具结果 | `<\|tool_result_start\|>`、`<\|tool_result_end\|>` |

### 词表发布

1. 在 `nanochat/tokenizer.py` 增加从已验证的 v1 tokenizer 派生 v2 的方法。原 pattern、全部 `mergeable_ranks`、既有 special 和 BOS 逐项相等。以实际 `get_vocab_size()` 定位尾部，验证全部 ID 唯一且连续。更新快照读取、写入和版本检查。原 v1 快照继续可用于 Base。
2. 在 `scripts/tok_train.py` 增加拟议 `--append-chat-controls` 参数。现有训练步骤照旧生成基础词表，再调用追加方法。清单同时记录基础容量、最终容量、注册表、快照 SHA 和 `token_bytes.pt` 摘要。已有可信 tokenizer 也可通过同一个方法派生。`runs/4060.sh` 新运行使用该参数，设置身份包含注册表及最终词表容量。
3. Base 从扩展后的 tokenizer 得到有效 `vocab_size`，模型沿用现有维度填充和构建逻辑。默认计算为 `13000 → 13009`，两者均填充到 `13056`。用小词表训练验收参数规模和 logits 的可用维度。实际默认词表的 9 个新增 ID 占用原有 padding 内的行。新 tokenizer 的 SHA 会触发已有 Base 缓存校验，旧 Token 缓存按新身份重建。
4. 旧版 `<|python_start|>` 等四个标记保留原 ID。新 chat wire 使用新的结构化标记，Engine 的 calculator 路径迁移到新标记和同一安全限制。拒绝旧 Base checkpoint 直接作为新版 SFT 的来源，提示使用匹配的 v2 Base。若将来需要迁移现有 Base 权重，另行验证逻辑行、输入嵌入、输出头、value embeddings 和 optimizer 状态。

### 模型序列示例

以下 `[...]` 表示可信控制 ID。JSON 对象自身作为一个普通文本片段编码。

```text
[BOS]
[SYSTEM_START]只返回可核查答案[SYSTEM_END]
[USER_START]123 加 1 等于多少？[USER_END]
[ASSISTANT_START][REASONING_START]计算 123 加 1。[REASONING_END]
[TOOL_CALL_START]{"arguments":{"expression":"123+1"},"name":"calculator"}[TOOL_CALL_END]
[ASSISTANT_END]
[TOOL_RESULT_START]{"content":"124","name":"calculator","status":"ok"}[TOOL_RESULT_END]
[ASSISTANT_START][FINAL_START]124[ASSISTANT_END]
```

协议用原始 ID 判断所有边界。第一处 `ASSISTANT_END` 结束调用消息，状态机仍等待结果。最后一处 `ASSISTANT_END` 才完成逻辑轮。调用与结果按序关联，原始 `tool_call_id` 保留在规范记录和生成记录中。模型输出的工具 JSON 含 `name` 与 `arguments`，运行时解析通过后按会话中调用出现的顺序分配稳定 ID。对话已提供的外部 ID 原样保留并用于校验。模型序列通过调用顺序表达关联，随机源 ID 留在来源记录中。

状态校验按以下转换执行，SFT 的裁剪位置也来自同一套转换。

| 当前阶段 | 有效转换 |
| --- | --- |
| 对话开始或上一轮完整结束 | 对话开头可接 System，随后接本轮 User。编码 User 后等待 Assistant。 |
| Assistant 回复 | 可写正文或 Thinking。没有待执行调用时，普通回复可以直接结束。带显式 Thinking 的回复须完成 Final，或先发出工具调用再继续。 |
| Assistant 发出一组调用 | 结束本条 Assistant 后等待 Tool 结果，下一条 User 与最终结束都被拒绝。 |
| 工具结果未齐 | 接受该组下一个合法结果，收齐后才能继续 Assistant。 |
| 结构化 Final 开始 | 仅接最终正文及 Assistant 结束标记。自然结束后提交整轮。 |

[tokenizer 快照与特殊 ID](../../nanochat/tokenizer.py#L80)、[已有 tokenizer 原子产出](../../scripts/tok_train.py#L172)、[模型的词表维度填充](../../nanochat/gpt.py#L211)、[现有默认词表容量](../../nanochat/training_config.py#L3)、[4060 运行设置](../../runs/4060.sh#L242)。

## 6. 编码、监督和截断

在 `nanochat/chat_encoding.py` 使用内部 `TextSegment` 和 `ControlSegment`。前者接收源文本和监督标记，通过当前普通编码路径分词。后者接收协议模块枚举中的标记，通过 tokenizer 注册表精确解析。原始消息可决定内容、角色和合法片段类型。每个规范的连续字符串或 JSON 对象一次 BPE 编码，显式拆开的源文本片段继续分别编码。冻结用例分别记录 `aaaa` 和两个 `aa` 产生的 ID。

结果包含 `ids`、等长 `loss_mask`、可选 `spans`、`protocol_version` 和 `protocol_sha256`。区间格式为 `[start_token,end_token)`，携带规范消息/片段下标、原始位置、`role`、片段类型和监督标志。文本区间引用原始字节范围，便于答案诊断。训练热路径构造 ID、Mask 和逻辑轮结束位置，验证时才物化诊断 spans。

| 区域 | `standard` | `reasoning_off` | `final_only` |
| --- | --- | --- | --- |
| BOS、System、User、Assistant 开始、工具结果及其边界 | 0 | 0 | 0 |
| Assistant 普通正文和工具调用 | 1 | 1 | 0 |
| Thinking 正文与其专用边界 | 1 | 0 | 0 |
| Final 开始标记和最终正文 | 1 | 1 | 1 |
| 结束调用消息的 `assistant_end` | 1 | 1 | 0 |
| 最终结束逻辑轮的 `assistant_end` | 1 | 1 | 1 |

`final_only` 要求用含明确最终答案的样本。`reasoning_off` 将步骤作为上下文并关闭对应监督。保持 SFT 已有的 `max_seq_len + 1` 原始容量及 `targets = ids[1:]`、`loss_mask[1:]` 和忽略值 `-1`。在逻辑轮完成且工具调用全部闭合的位置做裁剪。容量边界落在某一轮内时，丢弃该轮及以后的内容。首轮放不下则按现有方式计数拒收。超限 prompt 仍由固定评测明确拒绝。

验证时将适配器声明的答案区间投影到原 Token 字节跨度。`answer_target_ce` 使用监督目标的子集，报告目标数、截断答案数，分别记录 Thinking、Final 的 Token 数和 CE。现有 `assistant_end` 命中率另拆最终停止与调用消息结束，避免统计混用。单独的分区报告不会引入加权训练损失。

[SFT 现有容量与目标位移](../../scripts/chat_sft.py#L718)、[答案区间字节投影](../../scripts/chat_sft_core.py#L229)、[验证损失与停止目标](../../eval/loss_eval.py#L213)。

## 7. 协议身份、checkpoint 和续训

在 `nanochat/protocol_identity.py` 用领域名、版本号和规范化 UTF-8 JSON 计算身份。JSON 键排序、固定分隔符，拒绝重复键和非有限数。源文件哈希、Git commit 和 `uv.lock` 仍由运行记录追溯。同步维护冻结输入/输出用例，评审时要求更改有可观察行为的实现同时更新相应声明和测试。

| 身份 | 记录内容 |
| --- | --- |
| `chat_encoding_sha256` | schema/片段版本、边界标记与 BPE 分段规则、文本与 JSON 编码规则、合法会话状态、完整轮裁剪语义和监督方案定义。 |
| `generation_protocol_sha256` | 控制 ID 的判定、停止优先级、生成与注入 Token 计数、parser 和工具暂停策略。生成规则单独变动时由这个身份反映。 |
| `rl_rollout_protocol_sha256` | reward 规则标识、奖励输入如何提取、失败轨迹处理方式、采样目标构造和随机种子派生。奖励规则单独变动时由这个身份反映。 |
| 运行时有效身份 | 单独记录 tokenizer SHA、注册表版本、有效工具 schema SHA、SFT 监督方案、数据摘要、适配器/采样和分布式配置。运行时兼容性按阶段比较实际消费的字段。 |

| 使用目的 | 必校验 |
| --- | --- |
| Base 原始文本训练与恢复 | 原有模型配置、词表、数据、rank、优化器和 RNG 校验。 |
| 用 Base 开新 SFT | Base 的 tokenizer 实际包含受支持的 v2 注册表和固定映射，模型配置与 tokenizer 严格相符。 |
| SFT 权重推理 | 权重绑定的编码协议及 tokenizer。运行时生成协议单独进入 CLI/评测记录。 |
| SFT 精确续训 | 上项，加 SFT 监督方案、工具 schema、完整数据与采样指纹、各 rank 读取 cursor 与 buffer、optimizer、有效学习率计划、RNG、scaler、已提交计数。若周期性生成评测会控制训练状态，须绑定对应生成评测身份。 |
| RL | SFT 来源的编码/词表和 GSM8K train/dev 证明。RL 精确续训另外核对实际生效的生成、rollout 与奖励规则、工具模式、采样配置、数据、固定探针、所有 rank 状态、优化器与 RNG。 |

1. 保留全局 checkpoint 文件格式 `v2` 与现有原子提交逻辑。新 SFT/RL 状态建议均升级为 `format_version=4`，由共享常量驱动 `chat_sft_core.py`、`chat_rl_state.py` 和 `campaign.py`。阶段历史运行只按其原有格式读取，当前训练入口遇到旧聊天状态给出迁移或新启动说明。Base 的旧 checkpoint 和 `migrate_checkpoint_tokenizer.py` 路径继续覆盖测试。
2. 新 checkpoint 在阶段元数据写完整协议记录，在现有 SFT/RL 权重 envelope 写由阶段绑定字段计算的同一摘要。结合原有 checkpoint ID、tokenizer SHA 和文件摘要互验。SFT rank 缓冲再存 `{chat_encoding_sha256, tokenizer_sha256, supervision_profile, row_capacity}` 或其明确的等价摘要，读入各 rank 后批量检查。
3. **恢复顺序**先检查 manifest、阶段协议、tokenizer 和权重绑定，再验证当前数据、采样、模型、有效精度、拓扑、缓冲和固定探针。各 rank 汇总检查结果后才恢复 optimizer、packer、scaler，并在已有提交边界恢复 RNG。若实际调度器由计划和计数推导，则同时核对两项并逐步验证学习率。用当前有效配置核对 optimizer 组策略。SFT 新开训练从 Base 选择性借用 optimizer 动量走单独路径。
4. `chat_sft_offline.py`、`campaign.py` 和自动选步接收阶段与期望协议。文件缺失或损坏保留现有报错/候选检查。运行身份或协议冲突抛 `CheckpointCompatibilityError`，阻止跨运行或跨协议静默回退。异常路径沿用已有原子发布次序，失败步骤不能设置 `best`/`final`。独立保存源数据、验证摘要、配置和源码身份供审计。

[权重与快照原子发布](../../nanochat/checkpoint_manager.py#L233)、[权重与 tokenizer 的现有互验](../../nanochat/checkpoint_manager.py#L598)、[已有自动选步语义](../../nanochat/checkpoint_manager.py#L1036)、[SFT 恢复验证](../../scripts/chat_sft_core.py#L261)、[RL 的 SFT 来源证明](../../scripts/chat_rl_state.py#L39)、[campaign 现有状态门槛](../../nanochat/campaign.py#L161)。

## 8. Engine、工具、CLI 和评测

`nanochat/engine.py` 继续负责采样、KV cache、强制 Token 和每行有效状态。新增 `nanochat/chat_generation.py`，以每行去重的实际 Token 事件跑共享 parser 与状态机，生成结构化结果。Base 的原始采样与 `infer_bench.py` 的固定步数路径继续使用现有生成入口。对话模式由各聊天调用方显式启用。

| 结果字段 | 使用约定 |
| --- | --- |
| `content`、`final_answer` | 分别为用于展示的普通正文及解析后的最终答案。Thinking、工具调用与工具结果有各自字段。仅有普通正文的文本任务可以把完整 `content` 用作评分文本，GSM8K 等明确要求结构化 Final 的任务须有完整 Final。 |
| `token_ids`、`token_sources`、`sample_mask` | 同长度记录实际续写 ID，来源为 `model`、`tool` 或 `protocol`。保留模型采到的终止 Token，工具结果和注入的 Assistant 起始控制 ID 的采样资格为 0。padding 与未激活行无事件。 |
| `finish_reason`、`terminal_token_id`、`incomplete` | `stop` 对应有效逻辑轮结束，`length` 是预算耗尽，`tool_call` 是等待结果，`error` 记录非法生成结构。保留 BOS 及其实际 ID 为独立诊断。最后一个预算位置采到合法停止 Token 时仍视为自然停止。 |
| `tool_calls`、`tool_results` | 保留原始或分配的调用 ID、工具名、参数和已完成状态。语法合法的调用经 schema 验证后才能交给现有 calculator。 |

- 计算器自动模式在组调用结束后用现有计算器得出结果，先检查整组结果、下一 `assistant_start` 和至少一个采样位能否容纳，再一次性注入。空间不足保留真实 `length` 和待处理调用状态。工具关闭时返回 `tool_call`。需要续答时提交那组调用对应的合法结果。工具错误作为有来源的 `status=error` 结果。结果缺失、非法模型输出和基础设施故障分别记录。
- CLI 同时保存可展示的 transcript 与可用于下一轮的已提交历史。自然结束时提交整轮原始 ID。长度不足、异常 BOS、格式错误的轮保留诊断和可见文本，下一轮从上一完整边界继续。重放结构保留原始 ID，避免把工具控制 ID 解码成文本后再分词。命令归一化与正常用户输入分开处理。
- RL 从 `GenerationResult` 的有效最终答案计算奖励。合法轨迹的真实模型采样结束标记继续计入 rollout 目标。模型生成的有缺陷轨迹按明确的失败奖励处理，并保留原始可用采样信息。运行异常沿用各 rank 协调失败。更新 `tensorize_rollouts`、RL 停止计数、dev 验证和固定策略探针。
- `scripts/chat_eval.py`、`scripts/fixed_eval.py`、`scripts/precision_compare.py` 和 `scripts/context_eval.py` 都接入显式 prompt 边界及新的生成解析或合适的分类逻辑。固定评测冻结题集 SHA、tokenizer、编码、生成、评分方式、历史模式、工具模式和每题 prompt 摘要。固定评测的自回放使用真实上一轮。未完成轮导致的依赖题按已声明规则记为 `blocked_prior_turn` 并在总数内记失败。相同评测协议的复跑可配对。跨协议结果用于描述协议行为差异。

[Engine 事件与强制 Token](../../nanochat/engine.py#L216)、[当前 CLI 历史](../../scripts/chat_cli.py#L100)、[当前 Chat 评测直接解码结果](../../eval/chat_eval.py#L148)、[当前 RL 奖励输入](../../scripts/chat_rl.py#L330)、[固定评测配对规则](../../eval/fixed_scoring.py#L590)。

## 9. 实施批次与改动清单

所有批次先在独立开发分支验收。新规则完成绑定并验收前，已有训练入口继续使用基线。最终联合切换所有聊天入口，再清理废弃 renderer。旧协议的对照由基线 commit 和冻结样例提供。

| 批次 | 主要文件 | 退出标准 |
| --- | --- | --- |
| 0. 基线 | `tests/test_tokenizer.py`、`tests/test_sft_trajectory.py`、`tests/test_chat_rl_entry_smoke.py`、相关评测 fixtures | 记录原始 ID/Mask/截断/数据顺序，保存一次小模型连续和恢复运行的结果。记录正式运行是否存在和旧产物处置决定。 |
| 1. Schema 与输入 | 新 `nanochat/chat_schema.py`、各 `tasks/*` 适配器、`data/verifiable_tasks.py`、`data/data_auditor` 的相关导入边界、拟新增 `scripts/chat_data_preflight.py` | 合法数据零意外改写，未支持字段可定位，预检与训练对同样数据得到相同判定。 |
| 2. 词表与渲染 | `nanochat/tokenizer.py`、`scripts/tok_train.py`、新 `nanochat/chat_encoding.py`、`nanochat/context_policy.py`、`scripts/chat_sft_core.py`、`scripts/chat_sft.py`、`nanochat/loss_eval.py` | 逐项旧 BPE ID 相等，新协议黄金序列可复核，训练 prompt 与推理 prompt 一致，跨工具裁剪不会留下半轮。 |
| 3. Checkpoint 与 pipeline | 新 `nanochat/protocol_identity.py`、`nanochat/checkpoint_manager.py`、`scripts/chat_sft.py`、`scripts/chat_sft_offline.py`、`scripts/chat_rl_state.py`、`nanochat/campaign.py`、`runs/4060.sh` | 错误协议和数据指纹在恢复 optimizer 前拒绝，新版精确续训通过，Base 读写和故障回退不退化。 |
| 4. 生成与消费者 | 新 `nanochat/chat_generation.py`、`nanochat/engine.py`、`scripts/chat_cli.py`、`scripts/chat_rl.py`、`scripts/chat_rl_rollout.py`、`scripts/chat_eval.py`、`nanochat/fixed_eval.py`、`scripts/fixed_eval.py`、`scripts/context_eval.py`、`scripts/precision_compare.py`、相关 reward | 正文、Final、工具、真实结束与原始历史可验证，RL sampled mask 和训练顺序正确，评测无参考泄漏。 |
| 5. 验收与切换 | `runs/4060.sh` 与使用新聊天能力的启动脚本、`README.md`、`docs/运行与评测/offline_run.md`、`docs/运行与评测/eval_protocol.md`、测试和运行报告 | 短程 Base → SFT → 恢复 → CLI/固定评测链通过，RL 小样本恢复通过，排除重复旧模板和绕过共享入口的调用。 |

估算 8–13 个工作日完成工程实现与小规模验收。实际数据全量扫描、CUDA 验证以及任何正式训练另外计时。第 2–4 批完成前避免在新目录外发布新版 checkpoint。

## 10. 验收、性能对照和回退

| 验收项 | 通过标准 |
| --- | --- |
| Tokenizer 与控制 ID | 所有已注册字面标记覆盖 System、User、普通正文、Thinking、Final、调用参数和外部结果。普通文字、Unicode 与空白做字节往返。原词表所有 Token ID、pattern 和既有特殊映射逐项一致。新增扩展严格落在快照允许的连续尾部范围。 |
| 编码与截断 | 冻结多轮和多工具黄金 ID、Mask 和 span。首答与工具续答各对比 SFT 的实际前缀。参考 reasoning、工具结果和答案的变动都不应改变首答 prompt。测试精确上限、差 1 Token、长度落在工具调用/结果、Thinking、Final 和最终 `assistant_end` 内。 |
| 生成及评分 | 测试 EOS、BOS、长度、工具等待、失败、相同预算的多行，以及 UTF-8 流式输出。含字面标记的普通 Token 不能停止生成。严格复制匹配与格式归一化分开。GSM8K 仅完整 Final 可评分成功，保持官方 test 与训练期 dev 隔离。 |
| 恢复与原子性 | 独立改变 chat、generation、rollout/reward、tokenizer、数据、监督方案和采样配置，验证只有消费该身份的场景拒绝。用 sentinel 证明拒绝时未调用 optimizer 与 packer 恢复。保留 rank 写入失败、文件坏损、旧 Base 读取和合法选步的回归。 |
| 连续与中断轨迹 | 同设备、同后端、同 dtype 和顺序，对照 Base/SFT/RL 小样本的每步输入、目标、优化器计数、LR、RNG、最终权重与数据读取顺序。CPU 确定性用例要求精确等价，GPU 容忍度在开测前固定。 |
| DDP | Linux/WSL 下两个 Gloo worker 调用与生产入口相同的错误汇总代码。让一个 rank 遇到坏数据，断言两个 rank 在规定超时内给出同一失败结论并保留上一有效 step。可用 CUDA 时另跑单卡和双卡 NCCL，记录缺少硬件的项目。 |
| 性能 | 相同机器与语料，每方案预热后重复至少三次，报告会话/s、分词 Token/s、CPU 峰值内存、稳态监督 Token/s、pack 利用率。分别比较相同输入 wire 的实现开销和新角色/工具控制标记导致的 Token 增量。建议把等价路径稳态吞吐回退不超过 5% 作为首轮门槛，审核后冻结。 |

现有回归可从预置依赖的 Linux/WSL 环境执行。新协议按 `test_chat_schema.py`、`test_chat_encoding.py`、`test_chat_tool_protocol.py`、`test_protocol_identity.py`、`test_chat_generation.py` 添加冻结样例和状态测试，在实施完成后纳入同一次 CI。

```bash
export NANOCHAT_OFFLINE=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled
python -m pytest -q \
  tests/test_tokenizer.py tests/test_tasks.py tests/test_chat_sft_core.py \
  tests/test_sft_answer_span.py tests/test_loss_eval.py tests/test_chat_sft_offline.py \
  tests/test_checkpoint_manager.py tests/test_checkpoint_faults.py tests/test_campaign.py \
  tests/test_engine.py tests/test_fixed_eval.py tests/test_chat_eval_report.py \
  tests/test_chat_rl_rollout.py tests/test_chat_rl_state.py tests/test_chat_rl_entry_smoke.py \
  tests/test_gsm8k_reward.py tests/test_context_policy.py tests/test_precision_compare.py \
  tests/test_cooperative_stop.py
NANOCHAT_RUN_SFT_TRAJECTORY=1 python -m pytest -q tests/test_sft_trajectory.py
python -m pytest -q tests/test_base_signal_resume.py tests/test_chat_rl_checkpoint.py
```

现有 RL 入口 smoke 测试用 `TinyEngine` 控制轨迹，适合检查恢复和优化步骤。本次还应增加使用真实 Engine、真实 tokenizer 和新 parser 的 CPU 集成测试，采样位置可喂入固定 logits 触发自然结束、工具暂停和预算耗尽，让测试能稳定复验每个分支。[现有 RL smoke 测试](../../tests/test_chat_rl_entry_smoke.py#L85)。

上线使用新的模型 tag、独立运行目录和新词表快照。在同一个 v2 checkpoint 上跑固定开发题和对应 CLI 历史校验，现有 15 道中文题作为工程回归。正式质量结论使用预先冻结的独立题集与数据去污染记录。失败时整组回退源码、tokenizer、缓存与 checkpoint。交付时逐项记录命令、通过/失败/未执行数量、性能明细和分阶段状态，提交检查排除训练数据与模型文件。

## 本次审核的验证记录

- 本地 `HEAD` 为 `e91ed923`，本轮为方案审核。前一版方案保留在独立文档中。
- 用实际 tokenizer 的 `render_for_completion` 对小词表实测，末条 Assistant 被去掉，而更早的 Assistant 正文仍留在 prompt。直接传入规范 `tool` 角色目前会被拒绝，因此新增角色时必须同时修改生成边界。
- 用锁定的 `tiktoken 0.11.0` 在手工小词表验证尾部追加 9 个控制 ID。22 组普通文本的 ID 对照一致，新增控制 ID 与注册顺序相符。默认模型填充尺寸按当前代码核算，尚未运行新版 tokenizer、完整训练、DDP 或 GPU 端到端验收。

首轮优化和保留旧聊天协议的对照方案见 [上一版实施方案](../规划/chat_protocol_implementation_plan_2026-12-14.md)。
