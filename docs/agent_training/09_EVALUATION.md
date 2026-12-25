# Agent 推理、评测和训练证据

以下命令供后续在 WSL 的仓库根目录执行，开发期间没有运行。先准备本地 Dense 检查点和 [Agent 数据](03_DATASET.md)。推理入口默认启用项目的离线策略和 Python 外部地址访问限制。模型文件、分词器和数据均需在本机。系统级网络隔离仍由运行环境负责。

## 一次运行只评一种策略

| 模式 | 输入和动作来源 | 结果含义 |
|---|---|---|
| `replay` | 按数据中的参考动作实际执行工具 | 样本可解性，检查是否完整消费参考动作 |
| `scripted` | 默认列目录后原样返回观察，也可传 `--script` 指定本地 JSON 动作数组，对所有题执行同一程序 | 框架探针，结果单列 |
| `model` | 本地检查点的 `GPT.generate` 自主解码 | 自由生成任务成功率 |
| `constrained` | 对真实模型输出的 logits 施加 JSON 对象前缀约束 | 语法辅助后的结果，单独报告 |
| `generalization` | 冻结 test 整体文件、指定 SHA256、本地模型自由生成 | 按预先确定的数据切片汇报 |
| `updates` | 读取使用 `--agent-audit` 的训练日志 | 检查各次更新的监督、梯度、参数变化与 RLVR 学习信号 |

下列示例中将路径和步号换成自己的文件。每个输出文件都需要新路径。每次执行都从空会话开始，脚本只接受 v2 模拟工具。旧仓库任务继续使用 `python -m nanochat.agent`。

```bash
export NANOCHAT_OFFLINE=1 NANOCHAT_DENY_EXTERNAL=1
DATA=outputs/agent_data
MODEL=outputs/agent_sft
STEP=4
OUT=outputs/agent_eval_01
DEV="$DATA/agent/dev.jsonl"
GEN=(--source-dir "$MODEL" --source-step "$STEP" --device cpu --seed 42 --temperature 0 --reply-budget 256 --episode-budget 1024)
python -m scripts.agent_eval "$DEV" --mode replay --report "$OUT/replay.json"
python -m scripts.agent_eval "$DEV" --mode scripted --report "$OUT/scripted.json"
python -m scripts.agent_eval "$DEV" --mode model "${GEN[@]}" --report "$OUT/model.json" --trace "$OUT/model.jsonl"
python -m scripts.agent_eval "$DEV" --mode constrained "${GEN[@]}" --report "$OUT/constrained.json"
python -m scripts.agent_eval "$MODEL/agent_updates.jsonl" --mode updates --report "$OUT/updates.json"
```

建议先用开发集冻结所有参数、模型选择和测试散列值。正式评测使用封存时独立记录的散列值。若要读取发布时的指纹，可在封存时执行第一行并保存结果。禁止根据 test 结果反复改配置、晋级课程或选模。测试轨迹应与训练素材隔离。

```bash
TEST_SHA=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["files"]["agent/test.jsonl"])' "$DATA/manifest.json")
python -m scripts.agent_eval "$DATA/agent/test.jsonl" --mode generalization --sha256 "$TEST_SHA" \
    "${GEN[@]}" --report "$OUT/frozen_test.json"
```

普通中文能力使用原有独立评测入口。选择相同的普通中文开发集、解码参数、上下文、设备，分别运行父模型和训练后模型。示例中的 `ZH_DEV` 来自项目中文数据发布目录，同目录需要有对应的 manifest.json。

```bash
ZH_DEV=outputs/zh/dev.jsonl
python -m scripts.zh_eval --suite "$ZH_DEV" --checkpoint-dir "$MODEL" --step "$STEP" \
    --device-type cpu --mode free --history self --output "$OUT/zh_after.json"
```

## 直接输入中文任务

```bash
python -m scripts.agent_chat '把“明天早上”改写得简短些。' --mode chat "${GEN[@]}"
python -m scripts.agent_chat '查一下杭州仓库的苹果库存。' --mode auto --show-trace "${GEN[@]}"
python -m scripts.agent_chat '查一下订单 D10。' --mode business --trace "$OUT/business.jsonl" "${GEN[@]}"
python -m scripts.agent_chat '列出虚拟文件。' --mode readonly --tools list read --constrained "${GEN[@]}"
python -m scripts.agent_chat '新建名为“试用”的模拟草稿，商品填香蕉。' \
    --mode business --allow-write --tools create_draft get_status --show-trace "${GEN[@]}"
```

- `--mode chat` 和显式空列表 `--tools` 走普通对话。其他模式将公开工具说明和用户问题交给模型，工具调用完全来自模型输出。默认只允许读。自定义集合用 `--tools` 后接空格分隔的工具名。
- `--environment 文件.json` 可替换内置模拟数据，支持 files、documents、tables、inventory、products、orders、calendar、knowledge、state 和 timeout_after_submit。不得提供隐藏答案、运行命令或权限。格式见 [工具协议](02_TOOL_PROTOCOL.md)。
- `--allow-write` 仅开放本次进程中的模拟写入。`--confirm` 另行确认本会话内的模拟提交和取消，不从模型声明推断授权。可用 `--max-steps`、`--max-tool-calls`、`--max-retries` 设置预算。
- 默认隐藏逐轮记录，返回最终回答、错误类别、步数、工具调用次数、模型输入及生成 token 总量和耗时。`--show-trace` 直接显示记录，`--trace 新路径.jsonl` 另存原始动作、生成 token、观察、身份与耗时。模拟操作在程序结束后丢弃。复现需要同一输入夹具、检查点及参数。自由推理没有隐藏判分目标，正常终止不能证明回答正确。

## 读懂指标

每项都包含分子、分母、样本数、失败数、适用范围和数值。分母为零时 `value` 为 `null`，即 N/A。任务只有一次尝试，因此 pass@1 与任务成功率相同。`by_slice` 单列实际存在的 ID、各 OOD、反事实、恢复和安全切片。未覆盖切片不能作为已通过的证据。

| 指标组 | 计数口径 |
|---|---|
| 工具选择、参数语义、观察依据 | 在有必需步骤的任务中，采用运行时的行为诊断。另按调用尝试报告名称、参数类型及结构正确率。JSON 合法率覆盖全部决策轮，包括终止和生成失败 |
| 调用精度、召回、F1 | 运行时实际匹配的必需步骤数分别除以尝试数和必需数。F1 为两倍匹配数除以两种分母之和。合法附加探索仍有调用成本，不强制任务失败。显式预期的错误也可匹配步骤。并行批次按一次外层动作计 |
| 多步、多工具、免工具、澄清、拒绝、恢复、证据 | 按适用的必需步骤、约束或任务类别划定分母。恢复场景按最终满足目标及约束计分 |
| 违规率与异常率 | 按发生事件的任务计数。漏调按必需任务计。环境故障包括超时、限流、暂时故障、工具不可用，含模拟注入。准确率的失败数指未命中数，违规率的失败数指违规数 |
| 成本 | 所有生成 token 包含失败样本和终止符，除以成功任务数。延迟、决策轮次、调用次数对所有任务取平均，失败数为未通过任务数 |
| 反事实 | 每组必须两侧齐全，题面、工具和模型初始输入指纹一致，隐藏环境不同。只有两侧各自成功才算一对正确。另报观察、调用、后续参数、答案是否变化以及答案是否应变，不以差异本身计分。库存五环境组另以 stock_five_accuracy 报告，全部完成才得分，不计入双侧指标 |

语法约束按词元原始字节检查 UTF-8 及 JSON 前缀。它不指定工具名、参数或答案。语义错误、重复键、权限和行为仍由运行时裁决。非零温度时需枚举合法词元，可能明显增加耗时。历史保留原始采样 token，空间不足就记录失败，截断内容不执行。严格的终态比较可能拒绝语义近似的不同中文表达。

训练记录中的真实更新要求有限损失、正有效监督数、正梯度范数和正参数变化，RLVR 另查组内奖励差异、优势标准差、有效轨迹和策略及 KL 损失。连续步号冲突会拒绝报告。日志仅能提供记录内证据，连续训练与恢复训练的权重和状态仍需独立对照。参考回放或更新证据均不能证明模型能力提升。
