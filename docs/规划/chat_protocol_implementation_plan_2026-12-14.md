# nanochat 聊天协议优化实施方案

审查基线为本地 `main` 的 `e91ed923bfffe254354332b55889ac31350c66fa`。本文覆盖数据导入、SFT、RL、推理、评测以及历史 checkpoint 的兼容策略。当前交付是实施方案，训练与推理代码尚未修改。

## 1. 结论与实施顺序

附件的主要方向成立。第一批优化应解决两件可验证的事：训练数据中有语义的字段能被明确消费或拒收，恢复训练时旧缓冲与新样本使用同一套编码规则。完成这两项之后，再提取共享编码层。**第一批可以用现有词表和模型权重交付，收益体现在训练正确性、可复现性和诊断能力。** 复制准确率、推理能力和吞吐的变化需要实测。

| 优先级 | 改动 | 上线条件 |
| --- | --- | --- |
| P0 | 固化当前训练和推理输出 | 记录 Token ID、监督 Mask、完整回复截断、打包目标、提示词和既有续训轨迹 |
| P1 | 增加消息校验和接收报告 | 新数据中的语义字段零静默丢弃，异常可定位到源记录 |
| P1 | 绑定聊天协议、checkpoint 和续训状态 | 匹配可恢复，字段缺失或冲突有明确路径，SFT、RL、campaign 一致 |
| P2 | 提取共享编码层，暴露片段区间 | 对兼容样本的 ID、Mask、截断、训练目标逐项相等 |
| P2 | 答案区域诊断和生成结束信息 | 原有评分可复现，CLI 能保留真实结束原因与历史边界 |
| 按需 | 工具轨迹收严、历史裁剪、长对话切窗、独立 System、Thinking、通用工具 | 分开做数据和模型实验，按预设指标决定是否采用 |

### 当前项目已经具备的基础

| 现状 | 实施判断 |
| --- | --- |
| 文本走普通编码，角色和工具边界直接加入协议 ID | 沿用这条路径。纯文本中的 `<\|assistant_end\|>` 仍作为普通内容编码。 |
| SFT 监督 Assistant 正文、结束标记和计算器调用，工具结果及其边界被屏蔽 | 将当前规则写成测试。`render_conversation(max_tokens=...)` 是原始前缀切片，SFT 的独立入口才保留完整回复。 |
| 前置 System 拼到首条 User，Assistant 数组的每个片段分别编码 | 保留原拼接方式和每次 BPE 调用的边界。对话两种写法可能同 ID，也可能仅解码文本相同。 |
| 权重、元数据和快照绑定 tokenizer；SFT 还能恢复打包器和 RNG | 缺口是聊天协议身份。相同词表下仍可改变角色组织、BPE 分段、截断或监督方式。 |
| 可验证任务已有答案区域 CE，Engine 已给出结束原因与模型/工具来源 | 在现有实现上补区间、结果状态和报告字段。 |

源码定位：[当前编码和截断](../../nanochat/tokenizer.py#L350)、[SFT 打包和目标](../../scripts/chat_sft.py#L718)、[checkpoint 发布](../../nanochat/checkpoint_manager.py#L233)、[答案区域评测](../../eval/loss_eval.py#L128)、[生成事件](../../nanochat/engine.py#L216)。

## 2. P0 · 固化对照基线

1. 在 `tests/test_tokenizer.py` 增加冻结样例。用固定的小词表和已有的旧式 ID fixture，验证单轮、多轮、连续 System、字符串和片段数组、复合 Unicode、首尾空白、空的历史 Assistant、空片段和成对计算器轨迹。每个特殊字符串覆盖 System、User、Assistant 字符串、Assistant 文本片段、`python`、`python_output`。样例期望来自当前实现的一次性记录，验收时从 fixture 读取。
2. 增加 BPE 边界用例。验证一段 `aaaa` 与两段 `aa` 加 `aa` 可解码为相同文本却产生不同 ID。连续 System 和首条 User 全部使用原有 `\n\n` 拼接结果，一次编码。对精确复制用例记录原始 UTF-8 字节和严格匹配结果。
3. 针对 `assistant_end` 前一位、恰好在边界和超出一位三个长度验证 SFT；另测第一条完整回复放不下、尾部存在 User、以及最后一轮被裁掉。对原始前缀切片和 completion 长度拒绝分别加测试。对打包后的 `rows`、`masks`、`document_ids`、样本顺序、有效目标数和 padding 建立对照。目标只在数据层做一次 `[1:]` 位移，忽略值继续使用 `-1`。
4. 固定一个真实 SFT checkpoint、一份题集、推理配置和 tokenizer 摘要。逐题保存 prompt ID 摘要、生成 ID、结束原因和严格评分。用相同 checkpoint 和相同后端复跑，另用 `tests/test_sft_trajectory.py` 检查两次更新的连续和恢复轨迹。

源码定位：[tokenizer 回归](../../tests/test_tokenizer.py)、[SFT 续训轨迹](../../tests/test_sft_trajectory.py#L89)、[固定题集协议](../运行与评测/eval_protocol.md)。

## 3. P1 · 消息字段校验与数据接收

### 消息契约

在 `nanochat/chat_encoding.py` 先落一个共享校验入口。校验语义放在原始记录仍包含字段的位置，供 tokenizer、SFT、固定题集和新适配器调用。各入口声明用途，分别覆盖训练文档、completion 提示和仅用于适配的原始记录。

- v1 接受前置 `system`，随后 `user`、`assistant` 交替。`system`、`user` 使用字符串，`assistant` 使用字符串或 `text`、`python`、`python_output` 片段。渲染历史时允许原有空 Assistant 字符串；训练是否存在可监督目标由完整回复与打包规则判定。尾部 User 能参与现有的长度和裁剪统计，但无法构成新的训练回复。
- 消息与片段只接收明确约定的字段，使用 `metadata` 容纳无语义信息。保留现有对话顶层的样本 ID、任务、选择项、来源等字段。禁止纯文本路径携带 `reasoning_content`、`reasoning`、`tool_calls`、`function_call`、`tool_call_id`、`recipient` 等未消费字段。原始记录顶层声明 `tools` 或 `tool_choice` 时同样由适配器消费或拒收。约束包括值为空的键，除非适配器针对特定数据源确认这是占位，并在接收报告中计数。
- 校验错误提供稳定错误码、原始 `message_index`、`part_index` 和字段名。样本位置由调用方补充为 split、逻辑样本 ID、任务及来源索引，或 Parquet 的 shard、row group、行号。错误记录只写位置和字段名。
- `render_for_completion` 的最后一条 Assistant 是占位或金标。明确检查其角色、字段和可接受形状，允许空占位。函数照旧只编码前缀。若调用方评估的数据含工具轨迹，先由适配器转换到 v1 类型。

### 训练与预检

1. 新数据适配器映射字段前检查原始 JSON。当前 LCCC 输入为 Parquet 的 `turns: list<string>`，继续使用它自己的清理和来源记录。通用数据审计流程会把消息缩减为审核所需字段，新增结构化训练数据时，语义字段的检查要安排在这类有损转换之前。SmolTalk、GSM8K、MMLU 和本地可验证数据使用同一套契约。
2. 把 `scripts/chat_sft.py` 当前按消息统计字符的逻辑放到校验之后、分词之前，避免 `.get()` 或内容形状问题提前变成普通异常。仅对需要变更的约束做校验，保持原字节与现有 `max_sft_chars` 计算口径。
3. `ConversationPacker._fill()` 当前把多种异常统一归为 `invalid_conversation`。对未支持的语义字段和角色使用专门错误类型。给旧数据先出一次全量接收报告和样本定位；新导入数据遇到此类错误直接阻止开训。运行期间若仍发现此错误，沿用训练现有的跨 rank 失败同步路径，在下一次训练 collective 前让所有 rank 一致退出。原有空样本、字符超限、完整回复放不下继续按各自原因记账。
4. 预检复用现有数据路径与数据指纹，按 split 流式统计总数、接收数、拒收数、字段出现次数、长度截断数量，并按原因保留有限个定位样例。报告绑定源数据和适配器版本。激活严格校验前先跑内置数据与实际 LCCC/可验证数据清单；若发现历史样本以前被静默接受，先确认影响。接受集合发生变化的训练使用新运行身份，旧 checkpoint 只有在证明已接受数据流一致时才走精确续训。

验收覆盖字符串正文附带非空推理或工具字段、片段内附带字段、显式 `null`、合法元数据、前置 System 后的原始下标，以及一张卡发现错误时所有 rank 的退出行为。要求新数据的未处理语义字段数为零。

源码定位：[当前消息读取](../../nanochat/tokenizer.py#L368)、[SFT 拒收分类](../../scripts/chat_sft_core.py#L358)、[数据审计的消息归一化](../../data/data_auditor/data_reader/normalizer.py#L105)、[LCCC 结构化输入](../../tasks/lccc.py#L18)。

## 4. P1 · 聊天协议身份与旧 checkpoint

### 协议记录和消费点

建议使用 `chat_protocol` 对象，包含数值 `version` 和小写 64 位十六进制 `encoding_sha256`。由共享模块维护 v1 语义描述，用键排序、固定分隔符的 UTF-8 JSON 计算 SHA-256。描述覆盖角色与控制标记、System 拼接、文本分段、工具顺序及 Mask、completion 占位、SFT 完整回复截断规则。具体 tokenizer 摘要、训练上下文容量、采样和打包配置分别由已有的快照和训练配置绑定。字段接收规则单独记录版本，影响接受集合的校验变动与数据指纹一起参与续训检查。另记共享实现文件的摘要供追溯。文件移动或变量重命名只要通过所有等价测试，仍可沿用 v1 对话身份。

| 写入或验证位置 | 实施要点 |
| --- | --- |
| 训练 checkpoint 元数据 | SFT、RL 保存顶层 `chat_protocol`，在现有原子保存流程内校验。继续使用现有 tokenizer snapshot、checkpoint ID 和文件清单。Base checkpoint 读写保留原约定，使用聊天渲染做评测时记录本次生效的 v1。 |
| `sft_resume` 和 packer | `sft_resume` 存同一个协议身份。每 rank 的 packer 状态存协议身份，并同时核对当前 tokenizer 身份。先检查全部 rank 的记录和运行中解析出来的协议，再装载 `ids/mask` 缓冲、训练状态和 RNG。遇到不兼容时终止，保留缓冲和 checkpoint 供原环境继续。 |
| `rl_resume` 和 SFT 来源 | RL 从 SFT 开始时读取 SFT 的聊天协议和现有 GSM8K dev 分割证明。RL 保存时写入自身协议与来源身份，续训检查当前协议、顶层和 `rl_resume` 一致，继续使用现有固定策略探针和 RNG 验证。 |
| 预检和 checkpoint 选择 | 接入 `checkpoint_manager.py` 的模型加载与 resume 候选校验，接入 `chat_sft_offline.py` 和 `campaign.py`。显式指定 step 时直接报告不匹配。自动选择只在同一运行身份内考虑通过校验的有效 step，并报告跳过原因。 |
| 评测与诊断 | `fixed_eval.py` 和 `precision_compare.py` 用聊天语义身份描述可比较的 prompt，同时在运行信息保留实际源码摘要。若评分规则、输出解析或历史反馈策略改变，为评测设置独立版本。 |

第一轮可以把协议字段作为 SFT v3、RL 当前版本和 checkpoint 文件格式 v2 的附加字段，集中处理新旧兼容，避免把三个现有版本号一起升级。现有消费者中 `chat_rl_state.py` 和 `campaign.py` 对 SFT v3 有显式判断；以后更换状态结构时要一起修改这些消费者。

续训可分两次检查。读取 checkpoint 元数据后先核验协议字段的结构、声明版本和摘要，将这步放到现有 optimizer shard 恢复之前。数据指纹和有效训练配置准备完毕后，再核对完整续训身份、各 rank 缓冲及 RNG。这样可以尽早解释协议不匹配，同时保留现有的数据一致性检查。

### 兼容策略

| 情况 | 行为 |
| --- | --- |
| 新 checkpoint 的所有身份一致 | 使用声明版本对应的 renderer，同时执行已有数据、精度、优化器、rank 和 RNG 检查。 |
| 旧 SFT/RL 权重，整体缺少聊天协议 | CLI 和评测可走 v1 历史兼容路径，显示缺少历史协议证明，报告记录实际使用的 v1。词表继续通过现有方式核验。 |
| 旧 SFT v2/v3 或旧 RL 的续训状态整体缺字段 | 只允许通过清晰的旧版兼容决策。用原运行源码记录或等价基线核对 v1，既有的数据、配置、tokenizer 和状态校验全部通过。接受集和缓冲无法证明一致时，使用原代码继续；需要迁移时另开运行并记录来源。SFT v2 的 RNG 谱系继续标为未验证。 |
| 部分位置缺字段、格式错误、版本未知或摘要不一致 | 视为不兼容并报出 checkpoint、step、字段路径和期望值；推理、评测和续训各自按其实际消费字段校验。带摘要的新快照不能因某处缺字段自动进入旧版路径。 |

`--allow-unverified-tokenizer` 仍只处理历史 tokenizer 信任。迁移保留原 checkpoint，新验证通过后再发布独立标记或新 step。用测试覆盖正常保存、字段篡改、rank 写入失败、旧版加载、同词表不同协议、协议相同但词表不同，以及自动选步只回退到兼容 step。

源码定位：[模型与 tokenizer 加载](../../nanochat/checkpoint_manager.py#L598)、[候选 checkpoint 校验](../../nanochat/checkpoint_manager.py#L822)、[SFT 协议检查接入点](../../scripts/chat_sft.py#L683)、[打包器状态](../../scripts/chat_sft_core.py#L505)、[RL 的 SFT 来源检查](../../scripts/chat_rl_state.py#L39)、[campaign 恢复检查](../../nanochat/campaign.py#L161)。

## 5. P2 · 编码层与答案区间

1. 在 `nanochat/chat_encoding.py` 实现共享渲染。内部每次写入明确是普通文本或已注册的控制标记，独立指定 `trainable`。`RenderedConversation` 返回 `ids`、`loss_mask`，并可选报告 `spans`。每个 span 使用半开区间 `[start_token, end_token)`，记录原始消息下标、片段下标和片段类型。System 与首个 User 使用一个共同编码的区间，记录共同来源，避免伪造横跨边界的 Token 归属。
2. 保留 `render_conversation()`、`render_for_completion()`、`render_next_turn()` 和完整回复截断入口的调用方式。常规 SFT 走不收集区间的热路径。验证、诊断或需要完整结果时开启 span。初期 packer 继续保存 `ids/mask`，答案计算走验证专用路径；如需缓存标注，等性能测量证明有价值后再扩展缓冲格式。
3. 可验证任务适配器产出答案的消息、片段和字符范围。复制、提取和 MMLU 可标整段，GSM8K 继续用已有终答案提取口径来定范围。以 UTF-8 字节将原文本范围投影到已有的 Token 区间，保留目前的字节相交规则。若答案随最后一轮被裁掉，记录 `answer_truncated` 和分母；若答案还在，确保其 Mask 是监督 Mask 的子集，排除边界与 padding，两者一同位移一次。
4. 评测报告输出 `answer_target_count`、`answer_target_ce`、答案裁掉数和各任务的严格匹配。已有指标的定义与旧版对齐。若以后要训练时提高答案权重，使用单独实验，按所有 rank 的加权有效目标总和归一化并和等预算基线比较。

验收要求 P0 的冻结样例、真实数据抽样、训练目标和提示词全部逐项一致。重构的性能门槛建议为同机、同数据、同配置下重复三次，SFT 稳态有效监督 Token/s 的中位数回退最多 5%，并记录 CPU 分词耗时、GPU 峰值和打包填充率。5% 是建议的工程放行阈值，实际测试前应冻结。

源码定位：[当前答案字节对齐](../../scripts/chat_sft_core.py#L229)、[打包后的答案 Mask](../../scripts/chat_sft.py#L782)、[CE 分母](../../eval/loss_eval.py#L266)。

## 6. P2 · 生成解析与 CLI

抽出消费 `Engine.generate_steps()` 的单样本解析器，供 CLI 流式显示与固定评测复用。按真实 Token ID 和 `token_masks` 收集 `finish_reason`、模型/工具来源、实际终止 ID、可见内容以及工具片段状态。保持增量 UTF-8 解码，样本列未激活时跳过。工具成功以注入的完整结果边界计数，遇到长度耗尽、调用未闭合或有调用但未返回时记录实际状态。如果需要区分计算失败和输出装不下，由 Engine 增加明确事件，只有 Token 流时报告结果缺失。`eos`、`bos`、`length` 保留现有含义。工具关闭时保留现有评分和可见内容口径。

CLI 继续按 ID 保存上下文。达到长度上限或遇到 BOS 时可为下一轮补历史用的 `assistant_end`，另记这是补写的边界，保持真实结束标签与截断计数。使用 `.strip()` 得到命令判断值和空白检查值，传给普通文本编码器的用户内容使用原始输入。`--prompt` 路径已经保留首尾空白。

固定评测现有 `--history self` 会把上一轮输出解码成文本后重新编码。若引入与 CLI 相同的原始 Token 历史，另设显式评测模式及独立身份。旧报告的 `--compare-with` 只接受相同评测协议，版本变化时用同一 checkpoint 和题集按新协议重跑对照。固定评测仍按容量规则拒绝超长 prompt。

验收包括自然结束、BOS、长度耗尽、普通文本里的控制标记拼写、空回复、不完整工具轨迹、工具输出刚好装下或装不下、短 UTF-8 多字节输出、以及 CLI 下一轮输入 ID。保留既有评分结果作为独立回归。

源码定位：[现有生成采集](../../eval/fixed_scoring.py#L69)、[CLI 写入历史](../../scripts/chat_cli.py#L100)、[固定评测反馈历史](../../eval/fixed_eval.py#L200)、[配对评测要求](../../eval/fixed_scoring.py#L590)。

## 7. 扩展项目的启动条件

| 项目 | 什么时候做 | 实施与验收 |
| --- | --- | --- |
| 计算器轨迹收严 | 新数据含未配对调用，或要分析工具错误 | 保持 v1 旧数据可读。新导入的训练数据要求调用与结果或显式失败配对；运行中可以等待结果。统计调用正确率、完整率、成功率和最终答案严格匹配。通用多工具等存在第二种真实工具再做，届时增加 schema、参数类型和调用 ID。 |
| 交互历史裁剪 | 实际使用频繁超限 | 记录请求拒绝率后提供可选策略，按完整对删除最旧轮次，保留系统指令、最新 User 和生成预算。旧 v1 的 System 需要从原始输入重建首轮，历史模型回复继续保留原始 ID。工具片段不可跨裁剪边界。 |
| SFT 长对话切窗 | 长度统计表明尾部完整回答有明显损失 | 统计被裁 token、轮次、长样本来源与答案裁掉率。完整对话先归入同一 split，再按轮切窗。同一对话和派生窗口保留相同 group ID，窗口标识稳定，对重叠历史只监督一次。新数据配方重新计算指纹，使用新训练运行。 |
| 独立 System | 产品需要模型区分系统与用户指令 | 在模型收到的序列中引入独立边界，先验证已用 ID 是否能逐个保留，再决定追加控制 ID 与扩展权重，或重训词表及模型。现有训练分配固定 ID 后会整体平移合并项；追加前须验证 tokenizer 校验、嵌入和输出层扩展、旧权重搬运及 optimizer 迁移。用角色等文本对照和多轮指令遵循题做 SFT 验收。 |
| Thinking | 已有质量可核验、带步骤和最终答案的训练数据 | 声明步骤、最终答案、历史保留、各区间监督和截断规则。先做可验证任务 A/B，匹配基础权重、数据来源和预算，比较最终答案严格匹配、答案 CE、生成长度、长度停止和格式完成率。独立生成边界随协议版本升级。 |

源码定位：[容量策略](../../nanochat/context_policy.py#L131)、[LCCC 完整回复裁剪](../../tasks/lccc.py#L135)、[特殊 ID 分配](../../nanochat/tokenizer.py#L130)、[GSM8K 适配器](../../eval/gsm8k.py#L53)。

## 8. 验收命令、上线与回退

在已装好项目锁定依赖的 Linux/WSL 训练环境，从仓库根目录运行以下回归。

```bash
python -m pytest -q \
  tests/test_tokenizer.py tests/test_tasks.py \
  tests/test_chat_sft_core.py tests/test_chat_sft_offline.py tests/test_sft_answer_span.py \
  tests/test_checkpoint_manager.py tests/test_checkpoint_faults.py \
  tests/test_chat_rl_state.py tests/test_chat_rl_checkpoint.py tests/test_campaign.py \
  tests/test_context_policy.py tests/test_engine.py tests/test_fixed_eval.py \
  tests/test_chat_eval_report.py tests/test_loss_eval.py
NANOCHAT_RUN_SFT_TRAJECTORY=1 python -m pytest -q tests/test_sft_trajectory.py
```

1. 先落 P0 的样例与对照报告。用冻结 checkpoint 跑一份旧代码逐题报告，另外用小批内置任务、LCCC 与可验证任务统计接收结果。
2. 接着发布数据校验和协议绑定两个独立提交。各自走 CPU 测试，再在现有 GPU 环境用独立 run 目录完成一次短 SFT、保存、停机、续训和评测。正向用同配置续训，反向只改变协议版本或摘要，确认失败发生在加载打包缓冲前。保留对应的旧运行目录、checkpoint 及源码版本。
3. 最后发布编码层与观测改动。用同一设备、权重、题集、生成预算和后端重复基线。对照 prompt 摘要、严格匹配、BPB/答案 CE、有效监督样本数、结束原因分布和通量。仓库的 15 道中文题用于发现回归；涉及质量结论时用另行冻结、完成去污染审计的正式题集。复制任务采用 `literal_v2` 和严格整段匹配，覆盖前后空白、换行、Unicode 和控制标记字面串。
4. 第一批上线要求兼容样本的编码、监督、截断和位移目标零差异，旧权重可在 v1 推理，兼容的真续训轨迹与连续训练一致，协议冲突能拒绝，新增语义字段有可定位的拒收记录。任一项失败时恢复到上个通过验收的代码版本。协议实验保存在独立运行目录，回退使用该版本对应的 checkpoint 和 tokenizer。

按一个人实施估算，冻结基线和数据校验约 1–2 个工作日，协议绑定与迁移测试约 2–3 个工作日，共享编码层、区间和生成诊断约 2–3 个工作日，合计约 5–8 个工作日。完整 GPU 对照和正式能力测试的耗时取决于所选模型与数据。

## 本次复核范围

使用实际 `RustBPETokenizer` 的方法、`tiktoken==0.11.0` 和手工构造的小词表复验。54 组特殊字符串隔离检查均通过。已复现 `reasoning_content` 和 `tool_calls` 被忽略、System 折叠后 ID 与 Mask 相同、BPE 分段改变 ID，以及未配对计算器调用被接受。探针没有使用 `rustbpe` 训练词表。

答案区间和损失评测合计 15 项 CPU 单进程测试通过。本机缺 `pyarrow`，未能收集完整的 SFT 核心测试。分布式评测回归、完整训练轨迹与 GPU 评测属于实施验收。checkpoint、续训入口、评测流程和数据适配器的风险依据当前源码核对。
