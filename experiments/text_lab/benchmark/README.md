# 三模型中文配对诊断

测试一个具体问题，材料只改了一个条件，模型的答案能否跟着变。`bench.py` 用 Python 标准库生成题目和离线计分，既不调用 API 也不生成模型回答。采集 nanochat 的真实回答需使用项目环境和指定检查点。**本轮仅开发，以下 WSL Linux 命令均未执行，暂无三模型实测结果。** 以下从仓库根目录运行，每次使用新目录。

## 1. 固定协议并生成题目

```bash
python -B -m unittest discover -s experiments/text_lab/benchmark -v
python -m pytest -q tests/test_paired_benchmark.py tests/test_quality_routes.py tests/test_evidence_training.py
bench=experiments/text_lab/benchmark/bench.py
run=$(mktemp -d)
python "$bench" make --profile strict --out "$run/probe" --seed 20261224 --groups 100
```

`strict` 生成 5 个题族，每族 100 对，每对 2 题，共 1,000 题。示例种子用于联调。正式测试前另选未用于训练和开发的私有种子，冻结模型和生成器，留存协议和题目摘要。更换种子只会变更样本，模板仍然相同。另行设计未参与开发的题型，才能检验跨模板泛化。

| 题族 | 成对变更 | 期望回答 |
| --- | --- | --- |
| binding | 同一段中改问不同人物 | 四位编号，保留前导零 |
| two_hop | 先定位负责人所管展柜，再查展柜编号 | 四位编号 |
| missing | 问有记录的人与缺少记录的人 | 四位个人编号或“未知” |
| revision_json | 取更正前或更正后的记录 | 严格的单字段紧凑 JSON |
| stock | 相同数量从入库变为出库，包含其他展柜的干扰 | 十进制整数 |

- `public/prompts.jsonl` 每行只有 id 和 prompt 或 messages。两问打散，id 由题文产生。messages 是固定历史，从 user 开始、与 assistant 轮流出现、以 user 结束。模型只回答最后一轮。
- `public/contract.json` 记载系统指令、模式、预算、题集摘要和协议编号。
- `private/gold.jsonl` 和 `private/manifest.json` 仅交给评测人。模型、工具和采样服务不能读到金标、私有种子或同组标签。两个子目录仅作文件分隔，不提供权限隔离。

### 业务场景与私有题集

`practical` 生成会议跨时区排期、退款对账、多轮改址、告警阈值、合同条款取证与分页代码阅读 6 类模拟任务。代码题只做文本比较。`custom` 可导入已脱敏、有授权、有唯一精确答案的真实任务，要求提前固定原始 JSONL 的 SHA256。两种模式与 `strict` 共用 v2 终止规则，分别计分。

```bash
python "$bench" make --profile practical --out "$run/work" --seed 81345 --groups 100
python "$bench" make --profile custom --out "$run/private-tasks" --seed 81345 \
  --tasks "$TASKS" --tasks-sha256 "$TASKS_SHA256"
```

`custom` 从文件读取全部题对，不指定 `--groups`。每行包含题族和恰好两个不同问题，金标是互不相同、没有首尾空白的非空字符串。题族允许不同题量。以下仅示范字段，正式评测需另备独立任务。

```json
{"family":"工单状态","pair":[{"prompt":"工单 A 已归档，只输出状态。","expected":"已归档"},{"messages":[{"role":"user","content":"工单 A 已归档。"},{"role":"assistant","content":"已记录。"},{"role":"user","content":"工单 A 已重新打开，只输出最新状态。"}],"expected":"已重新打开"}]}
```

v2 的协议编号同时绑定公开题目与私有清单摘要，覆盖金标、分组和导入源摘要。只向采集端提供 public 目录，评分端单独保留原始文件和可信协议编号。

## 2. 分别采集三个模型的真实回答

每题开启独立会话，使用协议里的 system 和完整 prompt 或 messages，不截断历史，不添加自定义停止词。每题只答一次，不传上题答案，只保存最终回答。先设置本地检查点目录 `SOURCE` 和已发布步数 `STEP`。采集端预留全部输出预算，超出模型上下文时拒绝采集。

```bash
python -m scripts.paired_eval collect --public "$run/probe/public" --checkpoint "$SOURCE" \
  --step "$STEP" --output "$run/n.jsonl"
python -m scripts.paired_eval score --suite "$run/probe" --answers "$run/n.jsonl"
```

三方各写一份 UTF-8 JSONL，行顺序任选。下列是 v2 单行字段模板，实际采集需替换标识、答案、终止原因和计数。

```json
{"id":"<本题 id>","contract_id":"<协议中的 contract_id>","mode":"model_only","role":"nanochat","model":"<权重摘要或带日期的模型版本>","answer":"<原始最终答复>","tool_calls":0,"finish_reason":"eos","output_tokens":12}
```

- role 在各自文件内固定，依次为 nanochat、claude、gpt。model 在同一文件内固定，三份文件的模型标识必须相互不同。使用实际模型版本和本地检查点标识。
- answer 是字符串。即使回答本身是 JSON，也要将其作为字符串保存。用 `json.dumps(record, ensure_ascii=False)` 逐行输出。拒答保留原文。超时或没有输出时保存空字符串，计为错误，并单独保存故障记录。
- 纯模型模式禁止检索、解释器和其他工具。外部记录实际输出长度、时间、推理档位、采样设置、错误和重试日志。默认输出预算是 256 token，可在生成题目时调整 `--max-output-tokens`。不同分词器和内部推理计费会影响预算可比性，应同时记录实际消耗。若模型无法遵守共同协议，单独列出差异，勿将其当成同预算对比。
- `output_tokens` 是预算内实际生成的 token 数，必须是非负整数，不能超过协议上限。nanochat 包含最后的终止符。外部使用原始返回的实际消耗，无法提供时不能宣称完成严格对测。无任何输出且没有生成 token 的失败请求记 0。
- 仅自然结束后才比较文本。三方可用标准化 `eos`，GPT 另接受 `stop` 或 `completed`，Claude 另接受 `end_turn`。预算最后一个 token 恰好自然结束仍可得分。自然结束但空答计错。
- 截断 `length`、GPT 的 `max_output_tokens`、Claude 的 `max_tokens`、nanochat 的 `bos` 及超时、错误、拒答、过滤、上下文不足等异常终止均留在分母内计错，即使文本恰好等于金标。三方通用异常值有 `timeout`、`error`、`refusal`、`content_filter`、`context_length`，其他适配值见 `bench.ROLE_STOPS`。未知原因或不合规计数导致整份文件被拒绝。
- 不指定 `--profile` 时保持 v1 兼容。v1 无 `output_tokens`，三方都含 `finish_reason` 才按自然结束计分。三方都没有时标记 `legacy_exact`，无法据此判断是否截断。不同记录或不同模型混用两种格式将报错。原生采集器始终记录终止原因。严格对测使用 v2 并加 `--require-strict`。

带工具测试在另一个目录生成，使用相同种子和分组数。准备一个非空文件，描述三方共享的工具名称、版本、参数、可见资料快照和限制。运行器应把相同说明和工具接口提供给三个模型。

```bash
python "$bench" make --profile strict --out "$run/probe-tools" --seed 20261224 --groups 100 --mode tools --tool-spec tools.txt --max-tool-calls 3
```

原生采集器只支持纯模型模式，带工具模式三方均需外部采集。带工具文件填写 mode 为 tools，记录实际 tool_calls，包括失败的尝试。协议写入工具描述文件的 SHA-256，题目相同但协议编号不同。计分器检查已记录的协议和次数，无法核实提供商内部执行、工具日志或真实身份。需要采集端留存原始请求和返回以供审计。

## 3. 计分

将同一协议下的三份真实回答保存到 `$run` 的 n.jsonl、c.jsonl、g.jsonl。使用未被占用的报告文件名。切换到业务或私有题集时，同步替换三方采集目录和评分的 `--suite`，重新采集到独立文件。

```bash
python "$bench" score --require-strict --suite "$run/probe" --nanochat "$run/n.jsonl" \
  --claude "$run/c.jsonl" --gpt "$run/g.jsonl" --out "$run/scores.json"
```

如缺题、重复、混用模型、协议不一致、超出声明的工具调用预算、题目或金标摘要变化，命令会报错退出。计分时仅移除回答首尾空白，逐字符比较，包括前导零、内部空格和标点。本任务的严格 JSON 分数同时受格式和事实影响，不能单独解释为事实准确率。

- diagnostics 按角色列出原始回答文件 SHA256、原始和归一化终止原因、空答数、可计分答案数和 v2 输出 token 总数。终止原因和外部模型标识依赖采集记录。
- single 按题计算准确率。both 以整对为单位，两问同时答对才计 1。每个题族单独报告，accuracy_pct 的单位为百分比。
- nanochat_minus_claude 和 nanochat_minus_gpt 的 delta_pp 是本地减参照的百分点差。ci95_pp 为 95% 配对百分位区间。每个题族内部以整对为单位有放回重采样，两个模型共用同一批被抽到的题对。默认 2,000 次，可指定 `--samples 5000 --bootstrap-seed 173`。
- constant_observed_gap 为真表示所有观测对的差值相同，区间可能退化。样本太少、题型太简单或两者都答错时，零差距不代表能力等效。此区间没有做多重比较校正，也没有覆盖训练种子、供应商版本和解码变化。
- 本套题定位短文关系绑定、证据缺失与约束执行问题。写作、长文、项目编程、复杂搜索和真实工具纠错需另行盲测，不能从本报告推断整体达到任一前沿模型。
