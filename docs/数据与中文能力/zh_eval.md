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
| verified | 同 rerank 和公开条件的短反馈 | 使用 [公开证据验证器](#公开证据验证器)，只有能明确复核的候选可被选中。无法判断的题型也会拒绝。 |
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

## 公开证据验证器

第 11 项使用 `zh-public-v1`。只向验证器提供当前用户题面和候选，
不传入参考答案、私有标注、环境或评分结果。只从模型已经生成且正常结束的回复中选择。
验证器仅给出短诊断，不向修订提示添加正确数值或参考引用。

- 支持既有的独立整数算式和中文课程的九类步骤题，包括逐步运算、找首个错步、
  排序、多跳、比较、交集、一次函数、条件与反事实。检查每步、结论和完整引用。
- 登记题按主体、时间、对象匹配所有记录。冲突需同时引用相关来源，缺资料用空数组。
  支持猜测、前提错误和草稿纠错。甲登记 3 本、乙登记 7 本时，引用乙回答 7 会被拒绝。
  即使甲乙数字相同，也须引用正确的主体。支持无编号的简单登记问答和带编号的 JSON 题。
- 专项档案引用支持年龄、地点、日期、负责人、关系及通过登记号连接的双段证据。
  一条编号资料占一行，标签采用方括号包围的单个英文字母，JSON 题需说明
  `answer` 和 `evidence` 字段。格式要求置于末行、紧随问题或独占首行。
- `passed` 才能触发验证早停。`failed` 表示格式、引用、步骤或结论有错。
  `uncertain` 表示无法可靠判断，可能是题型未覆盖、来源有歧义或资料格式无法解析。
  后两者都可进入修订，预算耗尽仍没有通过的候选时返回空答案并记 `rejected`。
  一般 JSON、自由文本、多轮省略指代等场景缺少相应规则时，请使用 `free` 或 `rerank`。
  该功能不能证明开放世界事实的真实性。

以下命令供后续 WSL Linux 使用。先设置本地课程目录、检查点、步骤和全新的报告目录。

```bash
python -m scripts.zh_matrix --config runs/zh_verification.json --data-dir "$DATA" \
  --checkpoint-dir "$CKPT" --step "$STEP" --device-type cpu --output-dir "$REPORTS"
python -m scripts.reasoning_search --source-dir "$CKPT" --source-step "$STEP" \
  --verification public --routing fixed --candidates 3 --refinements 1 \
  --prompt '甲今天登记了3本书。乙今天登记了7本书。问甲登记了多少本？'
```

配置 [zh_verification.json](../../runs/zh_verification.json) 在同一 dev 套件上分别运行
rerank 和 verified，逐份查看，各自绑定协议。单题搜索默认保留 arithmetic，
可用 off 关闭。中文课程单项评测用 `--mode verified` 启用，默认 free 不使用搜索。
新报告把验证器版本纳入协议摘要，旧版 verified 报告应单列。

逐次判定见 `search.trace[].verification_status`，诊断见 `search.issues`。
`checked` 只表示执行过检查，`verified` 表示最终选中了通过的候选。
`summary.verification` 单列通过与拒绝轮次、各状态尝试数、覆盖率、通过项中可计分的
正确率、通过却答错的数量，以及首答原本正确但最终拒绝的数量。`unchecked` 统计未形成
可检查候选的尝试，包括上下文不足。最终答案正确性仍由独立评分器判定。

第 11 项用例在 [公开证据](../../tests/test_zh_verification.py)、[步骤](../../tests/test_zh_steps.py)
和 [评测入口](../../tests/test_zh_eval.py)。本轮未执行，验收状态为 BLOCKED。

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
