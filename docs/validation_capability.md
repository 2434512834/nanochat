# 中文能力与泛化评测

本轮按用户指示只开发，下面的命令均未执行。静态检查、单测、生成、泄漏扫描和能力结果均为 **NOT VERIFIED**。本套题用于定位失误，规模有限，不能替代密封验收集或作为训练晋级依据。

## 入口和边界

在 WSL 的仓库根目录、已安装项目依赖和 pytest 的环境运行。独立命令需要全新的输出目录。以下变量指向本地已有文件，模型路径为精确的 `model_XXXXXX.pt`，训练清单为 JSONL。

```bash
cd /mnt/d/nanochat
python -m pytest -q tests/test_validation_capability.py
python -m scripts.validation.capability --output outputs/zh-blind --seed 42
python -m scripts.validation.capability --output outputs/zh-transfer --seed 42 --only-transfer
python -m scripts.validation.capability --output outputs/zh-controls --seed 42 --export-controls
python -m scripts.validation --module capability --profile cpu --seed 42 \
  --checkpoint "${MODEL:?}" --train-data "${TRAIN_JSONL:?}" --max-new-tokens 128 --timeout 3600
python -m scripts.validation.capability --output outputs/zh-scored --seed 42 \
  --answers "${CURRENT_JSONL:?}" --compare-answers "${BASELINE_JSONL:?}" --train-data "${TRAIN_JSONL:?}"
```

可将 `cpu` 换为 `4060ti`、`3090` 或 `a800`。同一模型单独评多组刺激可用主入口的 `--seeds 42,43,44`。每个种子对应自己的盲题，外部回答必须按种子分别导入。对泛化子集的导入也须带 `--only-transfer`。只导出清单不产生成绩。提供 `--answers` 后跳过本地生成。所有入口均不向外部模型发请求，不执行生成的代码或工具操作。

## 协议

1. 只共享 `questions.jsonl`，每行只有 `id` 和 `messages`。ID 由完整输入消息生成。生成器只接收消息。历史助手发言是固定确认语，当前轮无示范答案。多轮题考查给定历史下的回答，长期自生成会话需另测。
2. 每题返回一个 JSON 对象，每行一题，字段严格为 `id`、字符串 `answer`、字符串 `finish_reason`。JSON 题也以原始回答字符串保存。原始正常结束事件映射为 `eos`，其他结束原因保留原值并按失败计。无法确认结束原因时禁止猜测为正常停止。不得传入自报得分。缺项、多项、重复、篡改 ID、重复键和非法 Unicode 拒绝汇总。
3. 选填伴随文件 `<回答文件名>.meta.json`。其中 `suite_sha256` 取自本次导出的 `manifest.json`，`arm` 为 [实验配置](../configs/validation/experiments.json) 的一个分组名或 `external`。可补充 `model_id` 和 `notes`。另记录初始权重与数据划分 SHA256、种子、有效监督 Token、训练步数、上下文长度和生成设置。生成设置至少包含 `temperature`、`max_new_tokens` 和 `enable_tools`。无法证明的字段省略。配置中的种子和生成设置供实验设计使用，不会发起训练或自动填成实测条件。
4. 导入时按整套题的 ID 对齐。比较方向为当前回答减参照回答。报告 `comparison` 列出回答变化、分域准确率差值、未知条件与不一致条件。条件来自提供方声明，不能证明因果关系。相同内容且无从区分来源的两份记录拒绝比较。

## 判分和保密

| 能力 | 方式 | 证据边界 |
|---|---|---|
| A 文字操作、B 指令、C 语言、D 绑定、F 历史 | 字面一致、JSON 对象一致 | 保留原始格式要求，禁用提取最后一个答案的捷径 |
| E 风格 | 主体、动作、宾语、数量、时间、否定、长度，另统计四档是否严格变短 | 机械条件只排除明显错误，新增事实和语气交匿名评审 |
| G 推理、H 可靠性 | 单值或含步骤、证据编号的完整 JSON | 不接受正确末项掩盖错误中间值或伪造引文 |
| I 工具、J 编程 | 工具选择、参数、权限和预算决策，代码理解与补全 | 涉及生成代码、SQL、单元测试的开放题需人工评审，未在沙箱执行 |
| 泛化 | 独立分组，按原始事实、改写、换值、缺失、顺序、位置、干扰七项整组计分 | 每项都正确才计为配对成功 |

`scores.json` 内保留完整样本、结束事件、分组和协议摘要。闭式准确率的分母为全部非训练对照闭式题，空回答和截断占分母。开放题和训练对照另记数量。`failures.jsonl` 包含当前和参照的错误记录。当前回答存在错误时为 FAIL，待评审或缺少暴露证据为 PARTIAL。开放题无法因关键字命中而自动通过。无有效答卷时不得报告准确率。

只将 `review/ballot.jsonl` 交给评审，保留 `private.json` 在本机。评审在副本的 `ratings` 中将适用项填写为布尔值，其余留空值，禁止改动内容。代码与风格题可在 `factually_correct` 栏记录整体符合要求与否。以下命令独立计算人工指标，不覆盖原自动结果。

```bash
python -m eval.faithfulness_review outputs/zh-scored/review --score "${RATED_JSONL:?}"
```

## 训练暴露与泄漏

四组刺激分别设置四位数字、单跳、固定位置、较短操作链的训练对照。`--export-controls` 仅导出这些对照的监督对话，严禁把它交给生成模型。它不修改任何训练集。只有本地训练清单中可找到同一问答时才计入 `in_sample_accuracy`，这是清单内出现的证据，无法证明优化器实际消费过该记录。没有清单时暴露与污染均为 NOT VERIFIED。所谓未见数字、实体、模板、长度和领域均指相对受控对照的变化，不证明其他语料里从未出现。

扫描支持含 `messages`、`prompt`、`text` 或 `turns` 的本地训练 JSONL。要确认对照暴露，使用双消息问答或 `prompt` 加 `answer` / `response`。除明确的训练对照外，用户消息逐条经 `prompt_key` 检查精确重合，随后复用 `eval.near_overlap` 做四字符片段相似度和连续包含检查。命中会阻止生成与评分，先看 `overlap.json`。清单以外语料、语义改写以及模型内部记忆仍需独立审计。

## 修改记录

基线 `main@ce3656f`，在并行窗口工作区新增 `scripts/validation/capability*.py`、实验配置、独立测试及本文。调用链为统一入口或独立命令、题库与训练暴露扫描、盲题或本地生成、严格导入、单题与配对计分、匿名评审。复用 `data.capability_tasks.composition_group`、`eval.fixed_scoring.score_case`、`eval.faithfulness_review` 和训练入库 JSON 解析器。未修改正式基准答案、模型、训练配置、检查点或已存在的测试。

后续先运行上述单测，再按同一协议执行实际模型与外部答卷比较。高风险项包括泄漏、异常结束、错误分母、多轮历史混入答案及对照条件差异。未对模型能力、数值正确性、显存、吞吐、分布式或训练状态作实测结论。
