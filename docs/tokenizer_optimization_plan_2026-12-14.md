# nanochat Tokenizer 审计复核与最终实施方案

源码审计基线为 `e91ed923bfffe254354332b55889ac31350c66fa`。本稿合并最终四项澄清，作为冻结后的开发范围。验收状态为待实施。独立 System、Thinking 和结构化工具的设计见另一份审核稿。[完整聊天协议升级审核稿](chat_protocol_review_plan_2026-12-14.md)。

## 1. 审计判断与修正

**审计总体正确。** 当前 nanochat 的 BPE、固定特殊 ID、快照、普通文本隔离、流式解码和聊天渲染均有实现。近期最有价值的工作是改进 tokenizer 产物加载、补齐聊天协议绑定，并修复采样顺序与训练身份之间的实际缺口。

| 审计说法 | 核对结果与实施判断 |
| --- | --- |
| 默认词表 13,000，9 个特殊 ID 已固定 | 正确，13,000 是默认训练目标，实际词表取已有快照。固定注册表 v1 使用 `256–264`，旧式快照可能有其他映射，加载时按快照自身的版本和 ID 核验。 |
| 普通文本和控制 ID 已隔离 | 正确。`encode()` 的字符串和批量分支走普通编码。仓库现有字面量用例输入两种标记，并断言结果不含任何已注册控制 ID。建议扩展到全部字面量和各聊天片段，覆盖控制标记两侧相邻中文、英文、数字、标点。 |
| 已有完整的对话渲染 | 对当前角色和计算器路径成立。System 在模型序列里折叠进第一个 User。Assistant 附带 `reasoning_content`、`tool_calls` 等语义字段仍可能被静默跳过。还要注意 SFT packer 当前会将部分校验异常归为 `invalid_conversation` 后继续。 |
| 建立 tokenizer 和 checkpoint 绑定 | **词表绑定已经完成。** 现代 checkpoint 的权重与元数据写入同一 tokenizer SHA，加载时验证 JSON 快照、文件和词表尺寸。应补的是聊天协议身份及 SFT/RL 恢复时的兼容性检查。 |
| 外部 Pickle 加载值得改进 | 正确。独立 tokenizer 目录依然由 `from_directory()` 直接反序列化，数据转换和词表评测等入口也可传入该目录。现代 checkpoint 已走 JSON 快照。优先让独立 tokenizer 的正常输入和输出也使用现有 JSON 格式。 |
| 已改进采样，建议新增来源与语言报告 | 随机文件、row group、行和长文窗口已经存在，`sampled.by_source/by_domain/by_quota` 也已记录字符数。缺口在报告的分母与样本特征，更先要修复有序输入未绑定训练身份的问题。固定种子和随机乱序无法保证有限预算下的跨来源均衡。 |
| 空白文本过滤是低风险小改动 | 实际会改变送入 BPE 的字符内容、预算和不同样本的抽取顺序。作为新的训练采样选项单独验证。当前已经能确定纯空白样本及部分裁剪后的纯空白窗口仍会计入预算。 |
| 增加跨环境和 Transformers 兼容 | 一致性测试值得增加。GPU 用于验收 CPU 分词结果进入 GPU 训练时没有发生变化。Transformers 适配留给有实际调用方的独立迭代。 |

[默认规模](../nanochat/training_config.py#L3)、[原注册表与普通编码](../nanochat/tokenizer.py#L14)、[字面量测试](../tests/test_tokenizer.py#L269)、[聊天语义字段读取](../nanochat/tokenizer.py#L390)、[SFT 拒收路径](../scripts/chat_sft_core.py#L402)、[checkpoint 发布](../nanochat/checkpoint_manager.py#L233)、[Python pickle 安全文档](https://docs.python.org/3.12/library/pickle.html)。

### 新复现的两个兼容性问题

1. **排列不同的训练分片可以得到相同的训练身份。** `fingerprint_parquet_files()` 在计算摘要前排序，`get_parquet_paths()` 则按 `--dataset-path` 传入顺序返回每组分片。`tok_train.py` 从这个顺序开始按固定种子 shuffle，字符预算一满即停。最小复验中交换两个目录对应的分片顺序，预算为一个字符时分别采到 `B` 和 `A`，源摘要相同。已有产物复用只比较由该源摘要和参数构造的 `identity_sha256`，这两次配置可复用同一产物。[指纹与路径收集](../nanochat/dataset.py#L13)、[分片遍历与停止条件](../scripts/tok_train.py#L80)、[产物复用判断](../scripts/tok_train.py#L129)。
2. **旧 checkpoint 的序列化摘要和规范 JSON 摘要不能互换。** 部分旧 checkpoint 用反序列化后 `pickle.dumps(tokenizer.enc, protocol=4)` 的 SHA 验证。实验中，两种词表相同、仅字典插入顺序不同的编码器生成了完全相同的 JSON snapshot，却有不同的旧摘要。迁移必须有可信原始产物和明确的验证路径，不能把 JSON 哈希直接当成已通过旧摘要校验。[现有旧 checkpoint 加载和校验](../nanochat/checkpoint_manager.py#L471)。

### 最后五项复核

| 反馈 | 核实结论 |
| --- | --- |
| JSON Snapshot 资源限制 | 成立。原稿已要求受限读取，当前代码尚用 `read_bytes()` 将 checkpoint 快照整份读入，随后才解析并检查类型、映射和规范字节。现有模型词表大小校验已在加载权重之前执行。本稿将大小、结构和条目数校验进一步提前到 tokenizer 构造前。 |
| `token_bytes.pt` 完整性 | 成立，影响范围是直接读取缓存的默认回退分支和产物复用。Base 训练、Base 评测、SFT 已显式传入 tokenizer 并重算字节数。`tok_train` 复用已有产物时会验证缓存文件的 SHA。旧回退分支缺少这些检查。 |
| 采样环境和实际文本流 | 部分已经具备。现有 `sampling_policy` 记录 seed、`rustbpe`、`tiktoken`，缺 Python/PyArrow 版本和实际有序样本流摘要。新版按原有训练身份扩充。 |
| Chat Protocol 升级规则 | 成立。用同一 tokenizer、合法输入与受支持参数作比较。聊天规则改变 IDs、Mask、聊天监督语义或 prompt 时更新版本和 SHA。输入数据、快照或预算参数改变时使用对应身份。 |
| 聊天协议只保留一份实现 | 与原稿一致。提取模块时应在验收中验证调用路径与输出等价，旧接口保留为兼容转发。 |

[快照读取](../nanochat/checkpoint_manager.py#L443)、[词表大小核对](../nanochat/checkpoint_manager.py#L382)、[字节长度入口](../nanochat/tokenizer.py#L538)、[Base 训练](../scripts/base_train.py#L556)、[Base 评测](../scripts/base_eval.py#L370)、[SFT](../scripts/chat_sft.py#L454)、[已有采样身份](../scripts/tok_train.py#L129)。

## 2. 放行范围与实施顺序

| 批次 | 交付 | 放行条件 |
| --- | --- | --- |
| P0 基线 | 冻结原始快照、普通文本编码、聊天 ID/Mask、SFT 截断和打包结果 | 兼容样本可以逐 Token 回归，已有正常 Base 和 SFT 运行有可核对的参考。 |
| P1a JSON、历史迁移和字节缓存 | 独立产物默认读写有资源上限的 canonical JSON。历史 Pickle 走可信迁移。字节长度由活跃快照决定。 | 新旧等价快照的摘要和编码相同。越限输入在构造前拒绝，损坏派生缓存不会进入 BPB。 |
| P1b 聊天数据与续训 | 拒绝静默丢失的语义字段。记录当前聊天协议及数据接收规则，对 SFT/RL 的恢复身份执行检查 | 当前有效数据的编码输出不变，错误字段有定位，错误续训在 optimizer 或缓存恢复前停止。 |
| P1c 采样身份 | 训练身份纳入有序分片和影响采样的运行版本。发布时绑定实际送入 BPE 的文本流摘要。 | 同配置能复算文本流摘要。改变输入顺序或对应环境身份时，训练产物不会被错误复用。 |
| P2 工程整理 | 提取共享聊天协议、补编码参数校验、完善采样报告与性能回归 | 保持已有训练/推理语义，新增统计不改变训练抽取内容。 |
| 独立决策 | 空白过滤、配额再调整、Transformers、独立 System、Thinking 和通用工具 | 分别由真实语料或调用方需求触发，变化有独立身份和验收。 |

第一批沿用现有 BPE pattern、merge ranks、实际词表尺寸和特殊 ID，使用现有模型、检查点和兼容 Token 缓存。P1a 与 P1c 应在下次正式训练或复用 tokenizer 之前一起验收，P1b 应在导入新格式或开始长程 SFT 之前验收。若首次正式训练明确要求独立角色或 Thinking，再在开训前单独评审相应的序列、词表和数据变更。

## 3. P0 冻结边界与一致性

1. 扩展 `tests/test_tokenizer.py`。以固定 v1 词表、已存在的历史词表 fixture，以及一份可共享的真实 tokenizer 快照为对照。记录 Unicode、组合字符、汉字/Emoji、空白、制表符、CRLF、未完整 UTF-8 尾部在流式解码的行为。保留字符串空输入、空列表与空文档的现有业务语义。
2. 全部 9 个标记分别注入 System、User、Assistant 字符串、Assistant `text`、`python`、`python_output`。比较真实控制 ID 的顺序、次数及 Mask，与同位置的普通占位样例一致，另外核对普通内容的原始字节。工具结果的控制边界和文本都保持 Mask 为 0，生成侧仍按 ID 判断结束。
3. 比较同一文本的单条、整批、不同 batch size、1/4/8 线程、保存重载、进程重启、断网加载得到的完整 ID 列表。复用固定题集验证首轮、含 System、历史中含工具 ID、历史 Assistant 可为空、输出预算不足这些场景。对 `render_complete_assistant_prefix` 测试恰好装下、差一 Token、首条回复装不下。
4. 冻结打包后的 `rows`、`masks`、`document_ids`、`targets`、有效目标数及 cursor。保留 `max_seq_len + 1` 容量、`ids[1:]` 和 `mask[1:]` 单次位移以及忽略值 `-1`。CPU 与 CUDA 数据预处理对照使用同一份快照和 data loader，以搬运前后的输入与目标相等为准。

[已有边界测试](../tests/test_tokenizer.py#L269)、[现有快照一致性测试](../tests/test_tokenizer.py#L131)、[评测上下文入口](../nanochat/context_policy.py#L131)、[SFT 打包目标](../scripts/chat_sft.py#L718)。

## 4. P1a 使用 JSON 管理独立 tokenizer 产物

### 正常读写路径

- `nanochat/tokenizer.py` 复用 `to_snapshot_bytes()` 和 `from_snapshot_bytes()`，以 `tokenizer.json` 保存 canonical bytes。保持现有 snapshot 字节格式、哈希和缓存键。已知的 tokenizer 训练包版本从可信产物清单随读取返回，缺失时记未知训练来源。
- `scripts/tok_train.py` 沿用 staging 目录和原子发布。新产物 `tokenizer.json`、`token_bytes.pt` 和 `training_manifest.json` 同时提交，清单记录实际词表尺寸、快照 SHA 和各文件 SHA。`tokenizer.json` 的字节与现代 checkpoint `tokenizers/<sha>.json` 一致。
- 按入口统一选择快照。`get_tokenizer()` 和 `nanochat/offline.py` 使用一致的默认文件名，`scripts/tok_benchmark.py` 与 `data/cli.py` 的外部目录入口也走同一读取规则。`runs/4060.sh` 的 `tokenizer.sha256` 随新的产物清单记录 JSON 和字节缓存。本地 `scripts/tok_eval.py` 和新开 Base 自然使用共享 `get_tokenizer()`。固定评测和 SFT/RL 使用现代 checkpoint 内的快照。
- 区分完整性与来源。用户单独确认的 SHA 或可信 checkpoint 的绑定能核对相符内容。文件和它自带的同一份 manifest 同时来自未知来源时，manifest 只能证明文件彼此一致。外部 tokenizer 进入正式训练前需确认可信来源或独立提供快照 SHA。离线开关限制网络，来源信任由导入或迁移入口独立判断。JSON 缺失、损坏或身份不匹配时明确报错。

### Snapshot 资源上限与校验顺序

先按支持范围盘点项目现有快照和可信历史 fixture。以下是首版拟用上限，P0 用实际兼容样本确认后落实为常量。固定注册表 v1 仍要求 9 个特殊标记及其精确名称和 ID。13,000 是默认训练配置，已绑定 checkpoint 以其实际 `model_config.vocab_size` 为准。

| 检查阶段 | 首版规则 |
| --- | --- |
| 文件读取 | JSON 文件最多 16 MiB。对独立目录和 checkpoint 统一有界读取，最多读取上限加 1 字节供判断。直接从内存传入字节也检查大小。有预期 SHA 时对同一份字节校验后再解析。 |
| 字段结构 | 在 `json.loads` 使用 `object_pairs_hook` 或等效解析机制，遇到任一 JSON 对象的重复键立即拒绝。随后校验版本、精确字段类型、预期结构和原始数组长度，再做有界 Base64 解码。词表数组中的重复名字和 ID 单独校验，重复的 Token 字节值在解码时检查。 |
| 词表与内容 | 普通项与特殊项合计最多 262,144 条。每个普通 Token 解码后最多 4 KiB，并在 Base64 解码前检查表示长度。历史特殊项最多 1,024 个，单个名称最多 256 个 UTF-8 字节。pattern 最多 4 KiB UTF-8。 |
| 构造与 checkpoint | 构造前检查去重、完整字节覆盖、ID 连续、注册表、BOS 和规范字节。已知模型配置时先核对实际词表大小，再调用 `tiktoken.Encoding`。checkpoint 的现有最终一致性检查继续执行。 |

构造 tokenizer 前按完整内容匹配已审核的 pattern，首选项目当前 `SPLIT_PATTERN`。其他 pattern 仅在兼容路径中允许，前提是通过独立可信的快照绑定或显式可信导入确认来源。外部包自带的清单及摘要用于核对完整性。测试覆盖根对象和嵌套对象的重复键，验证在 Base64 解码前拒绝，并验证已审核 pattern、未知外部 pattern、可信历史 pattern、资源上限、词表尺寸不匹配及坏 JSON 的行为。[Python JSON 与 `object_pairs_hook`](https://docs.python.org/3.12/library/json.html)、[当前拆分规则](../nanochat/tokenizer.py#L48)、[现有快照解析和构造](../nanochat/tokenizer.py#L180)、[checkpoint 元数据重复键检查](../nanochat/checkpoint_manager.py#L392)。

### `token_bytes.pt` 派生缓存

**已验证的活跃 tokenizer 快照是字节长度的权威来源。** 训练和评测从该快照计算 `int32[V]`，包括省略 `tokenizer` 参数的入口。`token_bytes.pt` 是依快照计算的派生缓存和发布产物。缓存文件 SHA 与 `tokenizer_snapshot_sha256` 一起记录在可信清单，产物复用和打包校验继续检查两者的绑定。

仅可信兼容路径可以读取 `.pt`。先验证清单中的 snapshot 绑定与缓存文件 SHA，再对同一份已验证字节使用 `torch.load(..., map_location="cpu", weights_only=True)`。校验普通稠密一维 Tensor、形状 `(V,)`、`int32`、特殊 ID 均为 0，普通项逐值与活跃快照派生表一致。兼容路径遇到无清单、缓存异常或不匹配时记录原因并从已验证快照重算，无法验证活跃快照时明确失败。单独校验或发布缓存的命令报告产物校验失败，原文件留作核查。测试验证错误缓存无法参与 BPB。[PyTorch 2.9 序列化文档](https://docs.pytorch.org/docs/2.9/notes/serialization.html#torch-load-with-weights-only-true)、[现有旧回退分支](../nanochat/tokenizer.py#L538)、[已有产物 SHA 校验](../scripts/tok_train.py#L152)。

### 历史兼容与迁移

| 产物 | 接入策略 |
| --- | --- |
| 已绑定 JSON 的现代 checkpoint | 按原 path、SHA 与文件清单加载，无需重新发布。 |
| 自己训练的历史 tokenizer 目录只有 `tokenizer.pkl` | 提供一次性可信本地转换。建议新增 `python -m scripts.migrate_tokenizer_snapshot --source-dir ... --target-dir ... --trust-local-pickle`。只在显式选择可信来源时读取原文件，转换前后用同一快照 SHA、普通编码和 BPE 关键用例确认一致。目标写入不同目录，并保留原 manifest 与来源记录。 |
| 旧 checkpoint 保存了历史序列化摘要 | 扩展现有 `scripts/migrate_checkpoint_tokenizer.py`，要求独立确认旧文件来源，使用可信原始编码对象按现有旧协议验证摘要，再绑定 canonical JSON，原子写入新的 model-tag 目录。保留原 step 和 optimizer shard。精确续训仍由现有数据、模型和训练状态检查决定。 |
| 旧 checkpoint 没有历史摘要 | 沿用现有“确认原 tokenizer”语义，将来源标记为人工确认，并用原迁移命令的 `--model-only` 路径验收推理。 |

首次转换先从自己的小模型运行验证。不覆盖旧的 `tokenizer.pkl`、训练目录和 checksum 清单。已有脚本运行如果仍以 pickle 为身份文件，可用原代码续跑，或在独立目标完成迁移后再跑新脚本。新运行采用新版默认路径。`--allow-unverified-tokenizer` 继续只处理历史 checkpoint 未绑定词表的情况，显式 Pickle 迁移许可另行处理。

验收使用普通、可信的本地产物和调用拦截测试。验证正常入口、JSON 坏损和仅有 `.pkl` 的普通路径都不会调用 `pickle.load()`。同时测试可信迁移、文件缺失、摘要不符、清单残缺、断网、原子发布失败，以及 Base/SFT/固定评测和两次 `runs/4060.sh` 启动的路径一致性。

[独立目录加载](../nanochat/tokenizer.py#L154)、[正在使用的 JSON 解析](../nanochat/tokenizer.py#L180)、[离线资源检查](../nanochat/offline.py#L145)、[训练产物原子发布](../scripts/tok_train.py#L180)、[现有迁移入口](../scripts/migrate_checkpoint_tokenizer.py#L9)、[旧 checkpoint 的迁移验证](../nanochat/checkpoint_manager.py#L531)、[4060 产物清单](../runs/4060.sh#L260)。

## 5. P1b 版本化聊天规则和拒收语义字段

1. 初始绑定写为 `chat_protocol: {"version": 1, "protocol_sha256": "…"}`。SHA-256 对规范化 UTF-8 JSON 协议描述计算，包含版本、角色与控制边界、System 拼入首 User、文本分段、Assistant 监督、`python_output` 排除、完整回答截断和 completion prompt 规则。描述中排除摘要字段本身。`chat_protocol.protocol_sha256` 与 `meta.tokenizer.sha256`、tokenizer 编码行为版本及固定评测自己的协议摘要分别核验。训练接收字段的版本单独写入有效数据/恢复身份。
2. 先核查原始记录，再做现有的消息适配。对目前 v1 无法表达的 `reasoning_content`、`tool_calls`、`tool_call_id` 及未知的语义片段报稳定错误码，记录 `sample_id`、split、原始消息/片段下标和字段名。合法的普通元数据留在已知对话顶层字段或指定 `metadata` 中。导入格式有意将空字段当占位时，由命名适配器验证并计数。
3. 校验与正常 SFT 共用规则。新增扫描先复用现有样本定位和拒收记录。新数据中存在未消费语义字段应阻止开训，运行期错误沿用现有 rank 汇总逻辑。历史数据先运行接收报告。若接受的样本集合或原始 bytes 发生改变，使用独立运行身份。
4. 在 SFT 权重 checkpoint 记录实际 encoder 身份，在 `sft_resume` 和各 rank 已编码缓冲绑定编码、接受字段策略、tokenizer 和已有数据统计。读取时在恢复 optimizer/packer/RNG 前核对。RL 作为当前已存在的消费者，校验 SFT 来源的编码协议、现有 GSM8K train/dev 证明和本身的续训身份。Base 的纯文本训练继续使用原有的 tokenizer 与 dataloader 身份。`campaign`、离线预检和自动选步识别缺字段和实际冲突。
5. 旧的、整体缺少聊天身份的 checkpoint 可在当前兼容 v1 下用于推理，报告注明历史协议未绑定。精确续训须通过原运行的源码/配置及接受集等价验证，否则使用原运行的代码与环境。带有新字段的 checkpoint 遇到摘要错配或部分缺失直接拒绝，旧版兼容路径不能吞掉这类错误。历史 SFT 的 RNG 和数据完整性要求继续分别检查。
6. 在固定评测记录生效的 `chat_protocol`，配对评测继续绑定题集、评分规则、tokenizer 和实际 prompt。源码重排时保留实现摘要供审计。旧评测报告只有源码 renderer 指纹时，按新记录格式重跑同一 checkpoint 避免含混可比性。

### Chat Protocol 升级规则

版本判断以**同一 tokenizer 快照、同一有效输入、同一支持的参数**为对照。哈希根据包含版本的规范化聊天规则计算。冻结样例同时比较完整 IDs、Mask、截断边界、聊天监督目标和生成 prompt。未来改动若改变任一相关输出，应从调用规则确认受影响的身份，独立校验旧 checkpoint 能否读取和续训。

| 改动 | 应更新的身份 |
| --- | --- |
| System 拼接、控制 ID 插入边界、BPE 片段拼接规则、Assistant 或 Tool Output 监督、完整回答截断语义、completion prompt 规则发生改变 | 必须升级 Chat Protocol 版本与 `chat_protocol.protocol_sha256`。若同时改变 tokenizer 规则或特殊注册表，也更新对应的 tokenizer 身份。 |
| 模块移动、改名、日志或诊断区间改动，冻结输出保持一致 | 维持 Chat Protocol 版本与 SHA，源码照常追溯。 |
| 同规则下换样本、换 tokenizer 快照、调整长度预算或采样参数 | 核对数据、tokenizer、训练配置或生成设置的对应身份，按其已有使用场景校验。 |
| 新增只拒绝原本未支持语义字段的校验，已支持样本输出一致 | 更新消息接收策略与训练身份。已有运行若接受集不同，换新运行身份。 |

验收包括已知语义字段、嵌套字段位置、空占位、合法 metadata、同 tokenizer 不同聊天 SHA、不同 tokenizer 相同聊天 SHA、单 rank 发现错误和 checkpoint 现代/历史路径。负例断言 optimizer 和已编码缓冲的恢复函数未被调用。正例比较连续训练与同配置中断恢复后的首批 ID、目标、损失、数据顺序及 RNG。

[当前 SFT optimizer 恢复位置](../scripts/chat_sft.py#L466)、[SFT 恢复配置检查](../scripts/chat_sft_core.py#L261)、[packer 状态](../scripts/chat_sft_core.py#L505)、[SFT rank 错误汇总](../scripts/chat_sft.py#L1613)、[RL 来源检查](../scripts/chat_rl_state.py#L39)、[固定评测 renderer 身份](../scripts/fixed_eval.py#L151)。

## 6. P1c 修复采样身份，P2 增加采样报告

### 输入身份与实际文本流

1. 在 `scripts/tok_train.py` 的 `sampling_policy` 中加入 `sampling_policy_version` 和 `ordered_shards_sha256`。沿实际抽样前的分片输入顺序，对 `(逻辑根 ID, 根内规范相对路径, 分片内容 SHA-256)` 记录列表计算规范 UTF-8 JSON 摘要。单根使用固定逻辑 ID，多根可移植配置使用跨机器稳定、在该配置内唯一的根 ID，不能仅用根目录名或传参位置。路径统一 `/` 分隔，保留大小写，分片必须位于声明根下。同一逻辑根和相对路径若指向不同实际文件，拒绝该映射。相同内容的不同逻辑分片各自保留，交换输入顺序会改变摘要。
   - tokenizer 训练身份使用上述可移植记录。用于同一分片集合校验的无序摘要，也从相同记录按逻辑根和相对路径排序后计算。既有包含绝对路径的 `fingerprint_parquet_files()` 保留原调用语义，在新版 tokenizer 清单可记为追溯字段。真实生效的来源/配额标签映射也纳入训练身份。根目录搬迁保持实际采样前顺序与标签时，训练身份保持一致。既有多根命令可继续使用本地运行身份，可移植复用需记录稳定根 ID。
2. 复用现有 seed、`rustbpe`、`tiktoken` 字段，增加 Python 实现与完整版本、PyArrow 版本。将这些影响采样与训练的字段和采样算法版本纳入训练 `identity_sha256`。源码、锁文件摘要和平台可沿用现有运行信息追溯。环境变化时用于核对重训或复用的身份变化，已有模型仍按原快照 SHA 读取。
3. 在实际送入 `rustbpe` 的迭代器边界累积 `sampled_text_stream_sha256`。SHA-256 先写入固定前缀 `b"nanochat-sampled-text-v1\x00"`。每个最终选中片段先写入 8 字节大端 UTF-8 字节长度，再写入原字节。只在裁剪、配额及字符预算处理后更新，一段一次，保留片段边界和顺序，直接流式更新 SHA。新版清单保存该摘要及文档数、字符数和 UTF-8 字节数。保存成功时一起发布快照 SHA。
4. `tok_train` 的日常复用先核对完整 `identity_sha256`、所有产物 SHA 和新清单中的文本流摘要是否存在。旧清单缺有序输入或文本流身份时，已有权重仍可按绑定快照加载，产物不能被当作已验证的新训练身份命中。首次正式训练验收或需要声称采样可复现时，按冻结清单用同一迭代器再算一次摘要并逐项比较。此复算只走采样，日常读取 tokenizer 不扫描训练语料。相同文本流用于证明实际 BPE 输入相同，最终编码器是否相同由快照 SHA 验证。[Python 随机数复现说明](https://docs.python.org/3.12/library/random.html#notes-on-reproducibility)。

最小正式回归用两个真实 Parquet 输入，验证根目录搬迁、不同根下同名分片、内容变化、交换 `--dataset-path` 顺序和来源标签变化。根目录搬迁保持逻辑记录和有效标签时摘要相同。交换顺序时分片集合摘要相同、有序摘要不同。重复同配置比较文本流摘要与快照。另测同拼接文本但不同片段划分、中文与组合字符、配额裁剪和尾部预算。运行版本变化应让复用身份失配。

### 采样报告

P2 保留 `by_source`、`by_domain`、`by_quota`，补字符占比、实际送入训练的样本长度区间和未标注份额。诊断计数区分 `empty`、`whitespace_only_document`、`whitespace_only_window`，并明确分母。缺可靠语言标签时报告 Unicode 字符类别和未分类份额。统计复用同一 iterator，不使用额外的随机调用。用现有 `scripts/tok_benchmark.py` 对冻结留出题集记录各类 Token/字符、字节/Token、P50/P90 和 CPU 编码速率。空白过滤和配额变更留给后续语料决策，本轮统计后保持现有采样内容。

[有序数据目录](../nanochat/dataset.py#L35)、[当前采样入口](../scripts/tok_train.py#L80)、[现有采样报告](../scripts/tok_train.py#L207)、[现有语料语言审计](../data/data_auditor/auditor/statistics.py#L219)、[词表压缩率与测速](../scripts/tok_benchmark.py#L48)。

## 7. P2 提取共享聊天层，收紧 tokenizer 参数

- `nanochat/chat_protocol.py` 是消息校验、角色映射、Mask、completion、下一轮和完整回复截断的唯一实现。`RustBPETokenizer.render_*()` 与原 `render_complete_assistant_prefix()` 仅作兼容转发。职责从调用方到共享协议，再到 tokenizer 的普通编码和注册控制 ID 查找。迁移时用调用点清单核对 SFT、CLI、RL、固定评测、context policy 和固定探针均经同一实现，再用真实 tokenizer 比较各入口的 IDs、Mask、截断位置和位移目标。回归测试同时覆盖旧包装器，防止它独立拼装序列。
- 保留当前 BPE 调用边界。前置 System 与首 User 仍拼成一次编码，Assistant 片段仍按既有边界分别编码。`render_next_turn()` 继续把历史原始 ID 接上新 User。共同的片段/字节区间可用于分析答案区域，有具体调用方时再生成详细 spans。精确复制保留业务数据原文，CLI 的输入规范化若要改变，单独作为行为修改验证。
- `encode()` 对 `prepend`/`append` 拒绝 `bool` 与无效 ID，允许现有受支持的有效整数。nanochat 的固定和快照词表 ID 连续。若扩展到带空洞的编码器，按实际词表检查 ID。协议控制入口接受明确已注册的名字，历史通用 `encode_special` 的行为先盘点调用方。批处理入口对线程数检查正整数。补齐 `encode("")`、`encode([])`、空文档与有效/无效 ID 的文档和测试。参数检查集中在入口，避免逐 Token 增加一次扫描。
- Transformers 适配等明确的 Hugging Face 调用方出现再做。支持范围从固定词表的文本 `input_ids`、padding 和 `attention_mask` 开始，分清是否自动加 BOS、左右 padding、原生模板调用和 truncation。词表导出使用可逆的字节表示，不能把 `decode([id])` 的展示字符当成唯一词表键。默认的 HF `add_special_tokens()` 可以扩展词表，因此固定词表适配需要明确拒绝变更或限制在已注册项上。[Transformers tokenizer API](https://huggingface.co/docs/transformers/main_classes/tokenizer#transformers.PreTrainedTokenizerBase.add_special_tokens)。

[现有编码参数与 UTF-8](../nanochat/tokenizer.py#L277)、[现有 System 和片段编码](../nanochat/tokenizer.py#L368)、[CLI 历史以原始 ID 拼接](../nanochat/tokenizer.py#L493)。

## 8. 验收、上线与结果记录

| 验收层 | 必过项 |
| --- | --- |
| 单元与数据 | 原 tokenizer 快照字节与 SHA 相同，冻结合法输入和真实抽样逐 ID 一致。新格式中未消费语义字段为零。有序分片身份能区分两个目录交换后的配置。报告的字符数和文本流摘要与实际送入 BPE 的内容一致。 |
| 安全与恢复 | 正常、越限、坏 JSON、外部仅 `.pkl`、可信旧产物迁移及独立 SHA 核验测试齐全。用长度、dtype、特殊 ID 都正确但有普通项错误的缓存做负例。错误协议和错误 data loader 状态在 optimizer/packer 恢复前拒绝，合法的 Base/SFT 现代 checkpoint 继续读取。 |
| 端到端 | Linux/WSL 预置锁定依赖，跑一次小型 tokenizer 训练、Base、SFT、保存和恢复、CLI/固定评测。保留旧的本地运行和跨 stage 的 tokenizer SHA 对照，并跑期间中断后再启动。双 rank 错误同步用现有 Gloo fixture，生产 GPU 用现有入口做数据搬运和 smoke 验证。 |
| 性能 | 在同机器用真实留出样本和已有 `tok_benchmark` 重复至少三次，记录 CPU 编码中位数、SFT 有效监督 Token/s 和数据预处理内存。建议等价输入路径的稳态吞吐中位数回退最多 5%，阈值在正式测量前冻结。报告专用语言分析独立计时。 |

现有定向回归命令在已预置依赖的 Linux/WSL 运行环境执行。新增用例按对应领域补入这些测试或同名专用测试文件。

```bash
export NANOCHAT_OFFLINE=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled
python -m pytest -q \
  tests/test_tokenizer.py tests/test_tok_train_provenance.py tests/test_dataset.py \
  tests/test_checkpoint_manager.py tests/test_checkpoint_faults.py \
  tests/test_offline_preflight.py tests/test_chat_sft_offline.py \
  tests/test_chat_sft_core.py tests/test_chat_rl_state.py tests/test_chat_rl_rollout.py \
  tests/test_chat_rl_entry_smoke.py tests/test_campaign.py \
  tests/test_fixed_eval.py tests/test_engine.py data/tests/test_token_cache.py
NANOCHAT_RUN_SFT_TRAJECTORY=1 python -m pytest -q tests/test_sft_trajectory.py

python -m scripts.tok_benchmark --tokenizer-dir "$TOKENIZER_DIR" \
  --samples-jsonl "$HELD_OUT_JSONL" --repeats 3 --output "$BENCHMARK_JSON"
```

正式训练前以 P1 项和适用的端到端验证作为放行条件。发布前先保留一个原快照与能加载的 checkpoint 做对照。新版独立产物和迁移产物用不同路径，原运行的 tokenizer、缓存、清单与 checkpoint 保持成套。失败时回退对应的代码与运行目录。交付记录填写实跑命令、结果数量、已验证的 tokenizer/聊天/数据/样本流摘要、Token 数差异及性能数据。完整 Parquet、Gloo 或 CUDA 未跑的项目记录为未验证。

## 本轮证据与限制

- 使用锁定的 `tiktoken 0.11.0` 和实际 `RustBPETokenizer` 方法，在手工小词表上通过 216 组角色与相邻字符检查。单条和批量、1/4/8 线程以及快照重载返回相同 ID。实测当前 `encode()` 接受 `bool` prepend 和越界 append。旧 pickle 序列化摘要差异也已复现，测试仅序列化了本进程创建的可信小词表对象。
- 直接运行源码中的采样 iterator 和文件指纹函数。使用两条模拟 Parquet 行分别验证交换顺序仍得到相同源摘要但不同样本、以及纯空白仍会耗用字符预算。完整 Parquet 读取端到端回归留待实施。
- 最后一轮使用该小词表和普通的本地测试张量复验。把一个普通 Token 的长度从 1 改成 2，缓存仍是正确形状的 `int32` 且九个特殊位置为 0。旧 `get_token_bytes()` 回退读取到了 2，显式传入活跃 tokenizer 的分支计算出了正确的 1。新建 canonical 小快照可逐字节往返，当前解析器已经拒绝类型不正确的 pattern 字段。建议中的资源上限与新缓存路径仍需实施后测试。

### 云端真实 LCCC 基线复验（2026-12-14）

- 云端 `/hy-tmp/nanochat` 是无 `.git` 的源码副本。归一化换行后，核对的 tokenizer、数据读取、tokenizer 训练与对应测试文件与本地审计基线一致。云端使用 Python 3.11.12、PyArrow 26.0.1、rustbpe 0.1.0、tiktoken 0.11.0 和 PyTorch 2.9.1。LCCC 训练、验证和测试分别有 6,819,450、19,996、9,997 行。基线测试 `test_tokenizer.py`、`test_tok_train_provenance.py`、`test_dataset.py`、`test_chat_sft_core.py` 合计 79 项通过，覆盖双进程 Gloo 用例。
- 从两个真实训练分片各取 6,000 行。在两个目录保留同名分片，验证逻辑根 ID、相对路径和内容 SHA 的探针在搬迁根目录后相同，交换顺序后有序摘要不同。旧 `tok_train` 三次各训练 150,000 字符。同顺序两次快照 SHA 一致，交换顺序后快照 SHA 改变，旧训练身份三次仍相同。实际小样本 tokenizer 有 13,000 项和 9 个特殊 Token，canonical 快照 252,674 字节，最长普通 Token 16 字节，pattern 122 字节。
- 在 RTX 5060 Ti 单卡，用 LCCC 小样本完成 2 步 Base、2 步 SFT，并从 SFT 第 1 步 checkpoint 恢复到第 2 步。连续与恢复路径权重逐位一致，最大参数差为 0，均提交 61 个监督目标，tokenizer SHA 一致。该链路使用 SDPA、FP32，关闭编译用于功能复验。云端证据目录为 `/hy-tmp/nanochat-tokenizer-verify-reCp1e`。
- 云端结果验证既有实现和便携身份方案的最小探针。四项变更目前已写入冻结稿，新增实现及其 Parquet、Gloo、CUDA 和 Base→SFT→恢复正式回归仍待开发后执行。云端使用独立目录进行验证。
