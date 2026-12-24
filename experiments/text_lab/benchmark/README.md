# 三模型中文配对诊断

测试一个具体问题，材料只改了一个条件，模型的答案能否跟着变。工具只生成题目、校验文件并计分，全部使用 Python 标准库，在 Python 3.12 上测试过。不会调用任何 API，不会生成模型回答。以下命令在包含 `benchmark/` 的目录运行。

## 1. 固定协议并生成题目

```bash
python -B -m unittest discover -s benchmark -v
python benchmark/bench.py make --out runs/probe --seed 20261224 --groups 100
```

第二条命令生成 5 个题族，每族 100 对，每对 2 题，共 1,000 题。每个输出目录都应是新目录。示例种子用于联调。正式测试前另选未用于训练和开发的私有种子，冻结模型和生成器，留存协议和题目摘要。更换种子只会变更样本，模板仍然相同。另行设计未参与开发的题型，才能检验跨模板泛化。

| 题族 | 成对变更 | 期望回答 |
| --- | --- | --- |
| binding | 同一段中改问不同人物 | 四位编号，保留前导零 |
| two_hop | 先定位负责人所管展柜，再查展柜编号 | 四位编号 |
| missing | 问有记录的人与缺少记录的人 | 四位个人编号或“未知” |
| revision_json | 取更正前或更正后的记录 | 严格的单字段紧凑 JSON |
| stock | 相同数量从入库变为出库，包含其他展柜的干扰 | 十进制整数 |

- `public/prompts.jsonl` 只有 id 和 prompt。两问打散，id 由题文产生。
- `public/contract.json` 记载系统指令、模式、预算、题集摘要和协议编号。
- `private/gold.jsonl` 和 `private/manifest.json` 仅交给评测人。模型、工具和采样服务不能读到金标、私有种子或同组标签。两个子目录仅作文件分隔，不提供权限隔离。

## 2. 分别采集三个模型的真实回答

外部运行器对每一题开启独立会话，使用协议里的 system 和题目的 prompt。每题只答一次，不传上题答案，只保存最终回答。为三个模型各写一份 UTF-8 JSONL，行顺序任选，字段必须严格一致。下列是单行字段模板，尖括号均需替换。

```json
{"id":"<本题 id>","contract_id":"<协议中的 contract_id>","mode":"model_only","role":"nanochat","model":"<权重摘要或带日期的模型版本>","answer":"<原始最终答复>","tool_calls":0}
```

- role 在各自文件内固定，依次为 nanochat、claude、gpt。model 在同一文件内固定，三份文件的模型标识必须相互不同。使用实际模型版本和本地检查点标识。
- answer 是字符串。即使回答本身是 JSON，也要将其作为字符串保存。用 `json.dumps(record, ensure_ascii=False)` 逐行输出。拒答保留原文。超时或没有输出时保存空字符串，计为错误，并单独保存故障记录。
- 纯模型模式禁止检索、解释器和其他工具。外部记录实际输出长度、时间、推理档位、采样设置、错误和重试日志。默认输出预算是 256 token，可在生成题目时调整 `--max-output-tokens`。不同分词器和内部推理计费会影响预算可比性，应同时记录实际消耗。若模型无法遵守共同协议，单独列出差异，勿将其当成同预算对比。

带工具测试在另一个目录生成，使用相同种子和分组数。准备一个非空文件，描述三方共享的工具名称、版本、参数、可见资料快照和限制。运行器应把相同说明和工具接口提供给三个模型。

```bash
python benchmark/bench.py make --out runs/probe-tools --seed 20261224 --groups 100 --mode tools --tool-spec tools.txt --max-tool-calls 3
```

带工具文件填写 mode 为 tools，记录实际 tool_calls，包括失败的尝试。协议写入工具描述文件的 SHA-256，题目相同但协议编号不同。计分器检查已记录的协议和次数，无法核实提供商内部执行、工具日志或真实身份。需要采集端留存原始请求和返回以供审计。

## 3. 计分

将三份真实回答保存为 n.jsonl、c.jsonl、g.jsonl。使用未被占用的报告文件名。

```bash
python benchmark/bench.py score --suite runs/probe --nanochat n.jsonl --claude c.jsonl --gpt g.jsonl --out scores.json
```

如缺题、重复、混用模型、协议不一致、超出声明的工具调用预算、题目或金标摘要变化，命令会报错退出。计分时仅移除回答首尾空白，逐字符比较，包括前导零、内部空格和标点。本任务的严格 JSON 分数同时受格式和事实影响，不能单独解释为事实准确率。

- single 按题计算准确率。both 以整对为单位，两问同时答对才计 1。每个题族单独报告，accuracy_pct 的单位为百分比。
- nanochat_minus_claude 和 nanochat_minus_gpt 的 delta_pp 是本地减参照的百分点差。ci95_pp 为 95% 配对百分位区间。每个题族内部以整对为单位有放回重采样，两个模型共用同一批被抽到的题对。默认 2,000 次，可指定 `--samples 5000 --bootstrap-seed 173`。
- constant_observed_gap 为真表示所有观测对的差值相同，区间可能退化。样本太少、题型太简单或两者都答错时，零差距不代表能力等效。此区间没有做多重比较校正，也没有覆盖训练种子、供应商版本和解码变化。
- 本套题定位短文关系绑定、证据缺失与约束执行问题。写作、长文、项目编程、复杂搜索和真实工具纠错需另行盲测，不能从本报告推断整体达到任一前沿模型。
