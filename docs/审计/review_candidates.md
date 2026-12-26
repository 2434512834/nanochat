# 第 13 项 · MiniMind 离线推理和工具调用转换

本轮只开发，所有新路径均未验证。原文和索引在下载报告所述的外部数据盘上，本地清单中的数量不能当作可训练条数。

## 修改前记录

- 基线为 main 和本地 origin/main 的 3f2d0953。工作区已有未提交的 Registry、review、local_recipe、admission、Agent 与训练管理改动。保留原状，依赖以项目声明的 Python ≥3.10、Torch 2.9.1、PyArrow ≥21、jsonschema ≥4.18 为准，未探测安装版本。
- 查阅仓库审计资料、[下载报告](../数据与中文能力/corpus_fetch_tFZAl9.md)、本地 inventory.csv、report.json 和 [审阅入口](../数据与中文能力/corpus_assets.md)。现有 prepare_downloads.adapt 把 MiniMind 的非空 reasoning_content、工具字段等分流到仅有 source_line 和 reason 的索引。chat_protocol 禁止直接编码这些字段。通用语料审阅旁表用于质量与去重，不能恢复调用顺序或判断推理是否成立。原始字段的分布仍未知。
- 计划只新增 data/review_candidates.py、scripts/convert_candidates.py、runs/review_candidates.json、tests/test_review_candidates.py 和本文。离线 CLI → prepare_downloads.adapt 与严格 JSON → 结构化推理或离线工具轨迹 → chat_protocol 完整监督 → 人工审阅 → QualityIndex → local_recipe.build/replay → chat_sft。新数据集只用于新配方，保留已有 13000 词表、特殊符号、训练状态、断点和默认入口。
- P0 风险包括错误重联、伪验证、工具观察误监督、留出数据泄漏和半成品发布。P1 风险包括格式覆盖不足、近重复召回、超长样本、极端数值、磁盘与数据身份变化。验收计划覆盖格式与错误边界、索引一致性、完整监督、审批绑定、跨分区隔离、重放与篡改。后续另测真实数据、SFT 的 Loss、梯度、参数及优化器更新、RNG、恢复、显存和吞吐，本轮均不执行。

## 1. 扫描候选

下面命令供后续 WSL Linux 使用。数据根目录 D 指向已授权的本地副本，TOK 指向正式分词器目录，TOK_SHA 由已有可信快照清单提供。每个输出必须是不存在的新目录。不得把原始文件、普通 SFT 派生文件和复核索引递归混为一份数据。

```bash
export NANOCHAT_OFFLINE=1
python -m scripts.convert_candidates scan \
  "$D/sft/minimind/sft_t2t_mini.jsonl" "$D/views_v2/sft_review.jsonl" \
  --config runs/review_candidates.json --tokenizer "$TOK" --tokenizer-sha256 "$TOK_SHA" \
  --output artifacts/minimind-review
```

[runs/review_candidates.json](../../runs/review_candidates.json) 中的原始文件与索引 SHA256 分别来自下载证据 inventory.csv 和第二版 report.json。其他批次必须同时指定与输入匹配的可信摘要。旧下载报告的 32768 词表试算不可沿用。CLI 要求词表大小 13000，按指定字节摘要加载快照并绑定其原有特殊 Token ID，兼容项目快照读取器支持的历史映射。默认 2048 个输入位置，包括完整助手结束符时移位前允许 2049 个 Token。kinds 可只留 reasoning 或 tools。min_reasoning_chars 控制推理最短正文。quality 使用既有质量信号，reject 列出的命中项拦截，其他标志保留以供审阅。min_han_ratio 默认为 0，调高它时需保留 language_ratio 拦截项。关闭全部功能只需不用此独立入口和配方。

- 按物理行流式复算 prepare_downloads.adapt 的分类，逐条匹配索引，连 other_schema 也须在原位。索引错误、非法原始 JSON、重复键、非有限数、孤立代理项、源摘要变化和缺行会阻止发布。内嵌工具 JSON 不合法时按单条拒绝。输出用目标锁、同文件系统临时目录和最终重命名，已有目标不覆盖。
- 推理只转换有显式 reasoning_content 的助手回合，正文和最终答案走现有 steps 分段，保留其他回合。纯整数答案与能完整解析的题面一起核对，复用推理入口的整数运算与整除规则、计算器的括号和加减乘运算。算错时拒绝，不把结果回填到答案。integer_answers_checked 只计这类答案，推理过程仍需审阅。
- 工具菜单取原始行、开头 system 或首个 user 的 tools。接受函数声明列表或其 JSON 字符串，参数 Schema 只接受自包含的基础类型、对象、数组、枚举、范围和长度等子集，拒绝外部引用及正则。支持直接或 function 包装的 tool_calls、function_call、独立的 &lt;tool_call&gt; 片段和 JSON 字符串 arguments。保留声明、真实问题和结果，复用 from_function_call 转成扁平动作。单次无 ID 调用只关联紧邻且无 ID 的观察。并发 2–4 个调用必须有不同 ID，按 ID 重排返回。工具观察使用带 observation 标记的 user 上下文，按现有协议不监督。助手动作与 finish 属于普通 JSON 文本监督，不占用 Python 工具标记。未知声明、缺观察、混合推理与工具、保留动作名和本仓库已知的写操作均不接收。
- 这是离线轨迹模仿，不导入可执行处理器，不访问外部服务，不把第三方函数注册到本地 Agent。Schema 符合性不能确认调用选择、结果可信度、权限或真实副作用。所有候选保留 semantic_status=unverified，不作为经过回放的 Agent、奖励或 RLVR 标签。
- manifest.json 的 source_counts 是原文件分类计数，decisions 按类别和首个拒绝原因计数。audit.jsonl 逐个索引位置记录原始字节行 SHA256、原因，对 needs_review 还记录分区与候选行 SHA256。candidates.jsonl 仅为待审样本。行摘要均包含原行结束符，CLI 会另打印整个清单的 manifest_sha256。真实可用量须等扫描、审阅和导出后统计。

## 2. 按审批记录导出

审阅者结合原行、候选消息、质量信号、来源许可、已知答案、敏感信息和权限检查后，生成独立 JSONL。每行的 source_line 和 candidate_sha256 取自同一条 audit.jsonl，按源行号严格递增。decision 为 keep 或 reject，reviewer 为实际审阅者标识。以下占位示例不能直接提交。

```json
{"source_line":12,"candidate_sha256":"从对应候选审阅索引复制的64位小写摘要","decision":"keep","reviewer":"审阅人标识"}
```

取得审核方确认的审批文件摘要 APPROVAL_SHA 和上一步的 SCAN_SHA。若有其他数据池或评测留出集，重复使用 --protect 指向每份本地 JSONL 及其已知字节摘要。支持 prompt、question 字符串或 messages 中的 user 文本。

```bash
python -m scripts.convert_candidates export artifacts/minimind-review approved.jsonl \
  --scan-sha256 "$SCAN_SHA" --approvals-sha256 "$APPROVAL_SHA" \
  --protect held-out.jsonl "$HELD_SHA" --output artifacts/minimind-approved
```

遗漏行记作 unreviewed。错误摘要、重复、乱序或不存在的审批会阻止发布。摘要绑定内容，审批人身份真实性由使用方核实。种子和第一条原始用户问题的规范化摘要决定分区，dev_permyriad 的默认 500 表示理论 5%。依次登记外部保护集、dev、train，后来的同题序列整条隔离。每个原始用户问题都参与跨分区的精确和字符 5-gram Jaccard 近重复检查。默认 prefix，near_threshold 为 0.9，改为 lsh 则为近似召回。候选上限耗尽即中止。未提供的外部数据不在检查范围内，改写和语义重复仍可能漏检。任一分区无合格样本则不发布。成功导出的 decisions.jsonl 与 manifest.json 记录审批去向、按类计数、train/dev 条数、输入及监督 Token 数和近重复统计。

## 3. 冻结独立 SFT 配方

EXPORT_SHA 为导出清单的摘要。freeze 在 CPU 读取已批准分区、以原上下文预算和同一分词器构建现有 local-sft-v1 配方，绑定 train、dev 和清单字节。构建及后续重放需要容纳已批准记录和索引的主机内存。仅在已有单卡配置、模型与词表一致并完成独立准入后向新的 SFT 任务传入配方。

```bash
python -m scripts.convert_candidates freeze artifacts/minimind-approved \
  --manifest-sha256 "$EXPORT_SHA" --tokenizer "$TOK" --tokenizer-sha256 "$TOK_SHA" \
  --output artifacts/minimind-frozen
# 后续使用现有 scripts.chat_sft 入口时追加的参数
# --sft-sampling-recipe=artifacts/minimind-frozen/recipe.json --max-seq-len=2048 --num-iterations=-1 --chatcore-every=-1
```

使用独立配方时勿同时传数据集路径、--reasoning-corpus 或 --verify-rl-holdout。已冻结配方记录绝对路径，精确恢复应保留同一路径和字节，不能用新审批重建后替换历史配方。已存在断点与模型未改。新增路径不启用 CUDA、采样、KV、优化器或分布式实现。

## 验收状态

建议后续在 WSL 运行 `python -m pytest -q tests/test_review_candidates.py tests/test_prepare_downloads.py tests/test_chat_protocol.py`，再用真实 13000 分词器、受控样本和完整数据验证转换覆盖率与审阅工作量。此次测试执行 0，训练、设备、性能、数据处理及精确恢复均未验证，发布结论为 BLOCKED。
