# 中文课程评测

## 开发前记录

本次基线为 main 的 ce3656fa。工作树已有训练、评测和实验改动，尤其
`eval/loss_eval.py`、`eval/strict*.py`，全部保留。项目约定 WSL Linux、
Python 3.10 以上、torch 2.9.1。本轮只开发，不启动环境验证。

现有 fixed_eval 支持按题打分和自生成历史，绑定对使用固定的两道四位码题。
课程行含完整监督对话、三联反事实及开放题，无法直接按该协议判定。
既有推理、工具和盲评模块可复用。模型是否具备相应能力仍未知。

本次拟增加 `scripts/zh_eval.py`、`eval/zh_generation.py`、
`eval/zh_scoring.py`、`tests/test_zh_eval.py` 和本文。调用链从本地
JSONL 字节快照和 checkpoint 进入 build_model、Engine.generate_steps、
collect_generation，按模式调用 scaling.search 或只读 Session，随后逐题计分、
按协议汇总和发布，开放题交给 faithfulness_review。

重点风险是参考历史泄漏、生成窗口少计、非正常结束误判、无效 JSON、
修订器接触答案、工具越权、缺项和混合协议改变分母。后续在 WSL 先做
异常输入、分组、校准、首错、权限、预算、回退和原子发布单测，再以原生
checkpoint 检查 CPU FP32 与 GPU 低精度、KV 边界、双历史及耗时显存。
评测不更新参数，不改训练游标、优化器、CUDA Stream 或分布式调度。

## 运行说明

下面的命令仅供后续在 WSL 中执行。将环境变量分别设为已发布数据目录、
原生 checkpoint 目录、保存步数和全新报告目录。单项命令的输出不能已存在。
评测矩阵需要已发布的完整课程，至少包含指定任务、交互工具和记忆题。
所有入口都在前台单进程运行。未给设备时默认为 CPU。

```bash
# 单项开发集。可以加 --suite-sha256 <hex> 改用外部固定的字节指纹
python -m scripts.zh_eval --suite "$DATA/dev.jsonl" --tasks binding memory \
  --checkpoint-dir "$CKPT" --step "$STEP" --device-type cpu --attention-backend sdpa \
  --mode free --history self --max-new-tokens 64 --output "$DEV_REPORT"

# 正式矩阵，按配置依次运行。任何一个子任务失败都不发布完整索引
python -m scripts.zh_matrix --config runs/zh_eval.json --data-dir "$DATA" \
  --checkpoint-dir "$CKPT" --step "$STEP" --device-type cuda --attention-backend sdpa \
  --output-dir "$REPORTS"

# 在相同数据、源码、设备、精度和解码协议下计算新 checkpoint 的回退
python -m scripts.zh_matrix --data-dir "$DATA" --checkpoint-dir "$NEXT_CKPT" \
  --step "$NEXT_STEP" --device-type cuda --attention-backend sdpa \
  --baseline-dir "$REPORTS" --output-dir "$NEXT_REPORTS"
```

默认读取同目录 `manifest.json` 中的 `files[文件名]`。只接受 dev、test、ood，
不会自动证明这些题目与外部训练语料无交集。不要把含答案的报告回灌训练。
矩阵绑定配置、清单和各报告 SHA256。每个报告记录协议、模型身份、实际输入、
生成结束原因、逐题结果和统计。若中途失败，保留已经完成的独立报告，重新运行
请使用新目录。只有目录内的 `matrix.json` 表示矩阵完整发布。

默认配置 `runs/zh_eval.json` 覆盖 test 和 ood。每个子报告对应一种条件。
贪心模式只用 seeds 的首项。搜索模式使用每一个 seed。要缩小范围，可复制
配置后调整 splits、jobs 和每次生成的上限。单项 `--compare-with` 接收同协议
旧报告。矩阵 `--baseline-dir` 按文件名匹配。回退率的分母为旧报告中原本正确
且可自动评分的题数，另存退步和改对的具体题号。

| 模式 | 模型实际接收的信息 | 限制 |
|---|---|---|
| free | 当前用户请求、按策略保留的历史 | 贪心，禁用计算器和工具 |
| constrained | 同 free | 屏蔽除助手结束外的协议 token，不强制 JSON 语法 |
| rerank | 同 free 和候选草稿 | 复用 scaling.search 投票和有限修订 |
| verified | 同 rerank 和公开条件的短反馈 | 检查支持的整数算式、显式 JSON 要求、引文编号、特定数字引用和编号运算步骤。没有可用规则时记录 checked=false |
| tool | 首个用户请求和模型实际调用得到的观察 | 仅处理 scoring=tool 的交互行，不读取参考动作作提示 |

普通模式处理非交互行，包括参数缺失和权限判断。报告记录排除的行数。
tool 模式只允许内存中的 list、read、search、document 和 finish，逐步检查
JSON Schema 和当前环境白名单。错误调用也占用轮次。上限为环境 max_steps
和 `--max-tool-calls` 中较小者，包含 finish。单列会话目标成功率和完整动作
序列匹配率，两者同时满足才算任务正确。该模式不执行代码、联网或更改文件。
编程任务默认保留盲评，仅在明确传入 `--sandbox-code` 后才对带有 code_suite
的函数用已有 Linux 沙盒评分。沙盒缺失会阻止此次指定的运行，不在主机直接执行。

正式多轮以 `--history self` 为准。使用原始生成 token 和一次助手结束标记，
与 `--history gold` 使用参考历史的诊断对照分开。脚本保留终止和上下文预算，
请求过长直接报错。生成截断即使文本碰巧匹配也不算任务成功。首次错误轮次
从 1 开始，整段全对为 null。单轮和多轮逐轮准确率分开，开放题不计入闭集分母。

搜索的每次调用最多生成 `--max-new-tokens`，总调用次数不超过
`--candidates` 和 `--refinements` 之和。首答贪心，其余按既有策略采样。
每个候选独立保留结束原因、提示指纹和预算。无合格答案记为 rejected；
验证器不会向生成回传标准答案。统计初答和最终正确率、纠错和误改、净收益，
以新增预填充 token、生成 token 和调用次数记录额外成本。它们不能折算为
未经实测的 GPU 时间或费用。

带条件嵌入的 checkpoint 可在单项使用 `--control auto`，读取第一条用户
指令中的精简等级。默认 off。矩阵加入 `--control-ablation` 会额外生成
style 同题开关两份报告，普通 checkpoint 不接受这一选项。四档平均字数和
同组严格逐级变短比例只描述长度变化。主体、核心字面量、数字和否定词留存均
为表面约束，语义保真度需另评。

## 如何解读

- exact_match 为原始字符串相等率。accuracy 只含可判定任务，并要求正常结束。
  JSON 对象按结构比较，推理题分别记录答案、步骤、证据和格式，全对才计入准确率。
  绑定三联题分别统计事实交换前后、问题改写前后两次均答对的比例和整组全对率。
  未见模板、长度、实体、组合按数据中声明的分区标签计算。
- 可靠性题的 confidence 为给出具体数字是否有充分依据的概率，校准目标为
  answerable。报告 Brier 和十个等宽区间的 ECE，只有正常结束且格式合法的
  回答可校准，另列缺失数。拒答、错答和无依据具体回答按封闭题词表统计。
  开放语义的幻觉率保留 NOT VERIFIED。所有无适用样本的率均标出 NOT VERIFIED。
- 报告兼容现有盲评。只将 ballot.jsonl 交给评审，保留 private.json 在本地。
  参考示例不是唯一可接受表述，无法判定的维度填 null。每条至少评价一个维度。

```bash
python -m eval.faithfulness_review "$REVIEW" --prepare \
  "$REPORTS/test.free.self.all.off.42.json" "$NEXT_REPORTS/test.free.self.all.off.42.json"
python -m eval.faithfulness_review "$REVIEW" --score "$RATED_BALLOT"
```

## 交付状态

已增加上述模块、矩阵入口和 `runs/zh_eval.json`。回归用例在
`tests/test_zh_eval.py`，覆盖分区、组完整性、EOS、双历史、修订与拒绝、
引用及步骤、校准、盲评、工具权限和调用上限、旧报告比较、发布冲突和矩阵计划。
本轮按要求未运行任何验证。模型能力、实测资源、隔离环境和真实端到端结果
均为 NOT VERIFIED，验收状态 BLOCKED。
