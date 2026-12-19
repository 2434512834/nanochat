# 评测协议与中文开发题集

本仓库提供 `eval/zh_capability_dev_v1.jsonl` 作为**开发用、人工编写的确定性小题集**。它覆盖复制、提取、三位内运算、基础逻辑、格式指令和姓名承接。15 题及答案可逐题复核；题量很小，尚未经过独立审题、目标训练语料的完整去污染、目标模型运行和统计功效验收，因此不能称为正式基准或据此宣称模型质量达标。正式测试集应由未接触调参的审题者按下述协议另行封存。

## 题目与评分

`scripts.fixed_eval` 读取本地 JSONL，每行需有唯一 `id`、`domain`、`slice`（`fixed` 或 `unseen`）、`metric`、交替的 `messages` 和参考 `answer`。可选 `family_id` 表示同一模板/实体/对话族，`origin` 记来源。多轮闭环题另需 `episode_id` 和从 0 连续的 `turn_index`；第 N 轮的标准历史必须严格等于前一轮输入加其参考答案。完整文件 SHA256 是题集版本标识，任何改题或改答案都需新版本。

评分器版本为 `SCORING_RULES_VERSION=3`。严格评分和题目声明的规则均使用助手正文 `completion`。含计算器表达式与结果的原始生成保存在 `generation.raw_completion`。`literal_v2` 要求完全相等，`nfc_trim_v2` 只做 NFC 与首尾空白处理，`zh_short_v2` 再允许至多一个句末标点，`decimal_literal_v2` 要求整个输出是一个十进制数字并接受有限全角数字映射。旧 `exact` 和 `numeric_last` 题集仍可读取。模型错答、空答或长度停止依然进入题目分母。只有计算器调用或工具结果的输出按空答处理。缺题、空题集、坏 schema 或非有限分数会使运行失败。

题目来源及 split 要先按原始文档、完整对话、题目族划分，再生成改写。对所有 Base/SFT/RL 训练、开发验证、最终测试及量化校准来源登记数据版本、原文/规范化哈希、group ID。精确跨 split 重叠必须为零；近重复候选要人工复核并留下调整记录。`python -m data.cli split-audit` 可对转换后的数据集生成审计 JSON；若传 `--split-audit-report`，固定评测校验报告已通过且其 `source_manifest_sha256` 与当前数据清单字节一致。报告还单列 `group_audit_available`：原数据没有 group ID 时不能据精确哈希检查声称题族隔离完成。`unseen` 题须声明 `source_hashes` 并提供训练哈希或 `--train-dataset-dir`；这只证明已登记来源的精确无重叠，改写及语义泄漏仍需人工确认。缺完整训练/校准清单时，报告是开发探索结果。

## 运行与可追溯性

在 WSL 项目根目录运行：

```bash
sha256sum eval/zh_capability_dev_v1.jsonl
.venv/bin/python -m scripts.fixed_eval \
  --source sft --suite eval/zh_capability_dev_v1.jsonl \
  --suite-sha256 <上一步的64位哈希> \
  --train-dataset-dir /data/converted/corpus \
  --split-audit-report /data/converted/corpus/split_audit.json \
  --tools off --history gold --max-new-tokens 128 \
  --output /data/eval/results/sft-dev-001.json
```

`--train-dataset-dir` 可重复，审计报告必须按相同顺序逐个提供。每个训练分片至少需要一个哈希列，提供的哈希列每行都必须有有效 SHA256。有 `unseen` 题时必须提供训练哈希，也可用 `--train-hashes` 指向每行一个小写 SHA256 的文件。精确重叠核查分批扫描训练哈希。题集和训练数据从本地读取。

默认 `--tools off` 报模型本体能力；`--tools calculator` 是不同协议，不能合并正确率。`--history gold` 使用题目给定的标准历史；`--history self` 把同一 `episode_id` 之前各轮**实际生成**的答案接回下一轮，报告逐轮及整段成功率与首个失败轮。两种历史模式也不能混成一个成绩。Base 可用 `--source base` 跑共同题集，但 Base 未经 SFT 聊天模板训练，格式差异应与原生文本 BPB/CORE 一起解释。

每题单独请求，无 Packing、无静默截断，固定贪心 `temperature=0`、单样本、种子 42。报告保存题目 ID、参考答案、原始生成文本、实际提示消息及 Token 指纹、严格/规则评分、真实 EOS/BOS/长度停止状态、生成 Token 数、工具调用及采样/强制 Token 来源、空答/短答/重复/替换字符告警。告警阈值可按题用 `regression_thresholds` 声明 `min_visible_tokens`、`max_repeated_3gram_ratio`、`allow_length_stop`；它不更改正确率分母。报告还保存题集/Tokenizer/评分器/渲染器指纹、checkpoint ID 与模型文件 SHA256、实际设备/dtype/后端、源码指纹和独立运行 ID。已存在输出默认拒绝覆盖；需显式 `--overwrite`。同时运行多个实验时各给独立输出路径。

比较 Base→SFT 或两个 checkpoint 时，锁定相同题集、Tokenizer、工具/历史模式、生成预算、评分器和计算协议：

```bash
.venv/bin/python -m scripts.fixed_eval \
  --source sft --suite eval/zh_capability_dev_v1.jsonl \
  --suite-sha256 <固定哈希> --tools off --history gold \
  --compare-with /data/eval/results/base-dev-001.json \
  --max-accuracy-drop 0.05 \
  --output /data/eval/results/sft-dev-001.json
```

比较器拒绝协议或题 ID 不一致，列出旧对新错、旧错新对，逐领域给 Wilson 95% 区间，并按 `family_id` 整族重采样给成对差值区间。没有 `family_id` 的题被当单独簇且显式标记。`--max-accuracy-drop` 应在观察新模型结果前预先确定；输出的门槛结论只是观测差值门槛，不是显著性证明。15 题开发集的区间会很宽，应看逐题错误并在独立大样本上复核。Base 原生 BPB/CORE、SFT 会话指标和答案区域 Loss 分开报告，不能用其中一个代替另一个。

旧 ChatCORE 入口 `python -m scripts.chat_eval -i sft` 现在也生成独立的逐题 JSON（默认位于缓存目录的 `chat_eval/<evaluation_run_id>.json`，可用 `--output` 指定）。报告记录任务/题号、输入与提示 Token 指纹、原始生成及真实停止原因、采样与工具强制 Token 标记、逐题正确性、Tokenizer/Checkpoint/设备/后端/源码身份。ChatCORE CLI 默认 `--tools off`；与历史默认启用工具的成绩需分开比较。类别题是给定候选集合的 logits 判别，没有自由生成停止状态，其 `finish_reason` 为 null。

## 开放式中文回答

日常对话、解释、建议等可有多种合格表达，不进入自动字符串正确率。正式开放题应单独封存 prompt、主题、明确约束、参考要点、事实来源、`family_id`、风险扣分锚点和题目版本。人工盲评表每条至少包含 `case_id`、匿名 `response_id`、`rubric_version`、`reviewer_id`、五项 0/1/2 分、逐项理由和复核状态。五项为相关性、事实正确性、历史一致性、流畅度、指令遵循；0 表示核心要求未达到或有明确错误，1 表示部分达到且有可指出的遗漏，2 表示达到且无实质错误。事实性无可核对依据时标记不可判定并由复核者裁决，不能自动给满分。

每份输出由两位不知模型身份的评者独立打分，固定随机顺序；任一维度相差 2 分或出现事实争议则由第三人带原始依据裁决。封存评分表、审题记录、裁决理由、盲化映射和评分规则哈希。发布前约定一致性门槛（如各维加权 Kappa ≥0.6）和最低可判定覆盖；未达门槛或题目有歧义时修订题集/量表并新建版本，不能回填旧协议成绩。程序题正确率与人工分数各自展示，禁止合并成一个含混总分。

## Loss 与上下文指标口径

Base 原生文本 BPB 用有效目标位置 NLL 总和除以 `ln(2) × 原始 UTF-8 有效字节总数`。分语言/领域/原文长度桶按目标所属文档聚合分子和分母，桶内不平均逐篇 BPB；每个互斥维度都须回和整体。SFT 会话文本 BPB、全部监督目标 CE、最终答案区域 CE 和自由生成正确率是不同量：答案 CE 只用与 shift 后 target 对齐的 `answer_mask`；若 mask 缺失或答案目标为零，指标为不可用而非零分。普通文本与可验证题还需分别列分子、分母、样本数和任务覆盖。

RULER 式检索探针可用 `scripts.context_eval` 在多个距离/长度测试“有效”上下文，而模型允许的最大 Token 长度只表示技术边界。此类合成探针结果应按位置、长度和干扰数单独列出，不等同于开放任务质量。最终测试集只用于阶段验收，不能用于 checkpoint、提示模板或评分器选择。

## 中文多轮开发集

### 四组独立对照

第二版开发集 `eval/zh_multiturn_dev_v2.jsonl` 包含 18 段对话共 78 轮，另有 6 道独立算术题。姓名记忆、改名、身份、指代、持续约束和话题切换各有 3 个变体。每个变体改变关键信息，避免只靠固定答案通过。算术题只要求给出数值，不强制调用工具。

在 WSL 的项目环境运行下列命令，将路径和步数换成实际检查点。此入口使用单进程，顺序加载同一检查点四次，并核对检查点、分词器和题集标识。

```bash
python -m scripts.eval_zh_modes --checkpoint-dir /path/to/checkpoint \
  --step 1000 --output-dir outputs/zh-modes-1000
```

四份 JSON 分别对应 `gold-off`、`gold-calculator`、`self-off` 和 `self-calculator`。对照时固定其中一个变量。不要合并四组准确率。已存在的报告不会被覆盖。

四组完成后，`comparison.json` 按题目 ID 对齐结果，分别记录两组都正确、都错误的数量，以及由错变对和由对变错的题目 ID。每次工具对照覆盖 84 项，每次历史对照只统计 60 个后续轮次，排除首轮和独立算术题。启用计算器只表示允许调用。结合 `sample_answers_by_tool` 判断实际使用情况。真实回接下的分数变化可能来自前几轮的不同回答。

多轮评测在输入长度和生成预算之外，按交互式 CLI 规则为助手结束标记额外预留 1 个 Token。单题无额外预留。`reserved_request_tokens` 记录完整的预留长度，实际生成上限保持不变。

- `sample_answers_by_tool` 按未调用、全部成功、至少一次失败分别统计答案正确率。分母为候选回答数，空组准确率为 null。
- `episodes.followups_by_domain` 排除每段首轮，便于单独观察后续问答。
- `episodes.after_incorrect_turn` 只统计紧接错误之后的轮次。在标准历史组中，下一轮仍看到标准回答，因此该指标只能在真实回接组中反映答错后的恢复情况。

### 第一版题集

`eval/zh_multiturn_dev_v1.jsonl` 包含 5 段对话、19 轮，覆盖改名后隔轮追问、身份区分、指代、跨轮约束和话题切换。它用于开发回归，样本量不足以代表模型的整体中文能力。原有 15 题开发集保持不变。

在已激活项目环境的 WSL 中，可用同一个 SFT 检查点分别运行两种历史模式。将 `--step` 和 `--model-tag` 固定到待比较的检查点，或核对两份报告中的 `checkpoint_id`。

```bash
suite=eval/zh_multiturn_dev_v1.jsonl
digest=$(sha256sum "$suite" | cut -d' ' -f1)
for mode in self gold; do
  python -m scripts.fixed_eval --source sft --suite "$suite" \
    --suite-sha256 "$digest" --tools off --history "$mode" \
    --max-new-tokens 64 --output "outputs/zh-multiturn-$mode.json" || break
done
```

`self` 复用上一轮实际 Token，保留工具调用和结果，去掉真实终止符后补一个助手结束标记，与 CLI 一致。`prompt_messages` 是便于阅读的正文视图，精确历史见各轮 `generation.history_token_ids`。`gold` 只使用此前各轮的标准回答。两种模式的协议指纹不同。

`episodes.accuracy` 按整段全部答对计分，`episodes.by_turn` 按从 0 开始的轮次统计，分母仅包含达到该轮的对话。`by_context_band` 按输入长度加预留生成预算分组。工具执行成功与答案正确分别计数。`chat_eval` 协议第 2 版与固定评测均按助手正文打分，原始生成保留在 `raw_completions` 或 `generation.raw_completion`。旧版工具成绩应按新协议重跑后再比较。
