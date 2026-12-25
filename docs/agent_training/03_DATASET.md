# 中文 Agent 数据与示范

这套生成器面向 WSL Linux 中的本地 nanochat。只访问内存中的模拟业务记录、文档、表格和虚拟文件。生成、校验和蒸馏都需要单独运行。本轮按要求没有执行这些命令。

## 数据生成与校验

以下命令从仓库根目录运行。输出路径必须尚不存在。同名目录会被拒绝，重做时请换新路径。

```bash
export NANOCHAT_OFFLINE=1 NANOCHAT_DENY_EXTERNAL=1
python -m scripts.agent_data generate --output out/agent-small --sample-count 24 --seed 42
python -m scripts.agent_data check --input out/agent-small
python -m scripts.agent_data generate --output out/agent-suite --sample-count 304 --seed 42 --max-steps 8
python -m scripts.agent_data generate --output out/agent-pairs --sample-count 12 --seed 73 \
    --task-family inventory --counterfactual-rate 1 --max-steps 2 --tool-count 1
python -m scripts.agent_data generate --output out/agent-long --sample-count 40 \
    --task-family chain --max-steps 32 --counterfactual-rate 0
python -m nanochat.agent out/agent-suite/agent/dev.jsonl --replay
python -m pytest -q tests/test_agent_dataset.py
```

一次生成会同时发布以下视图，所有视图均使用 UTF-8 JSONL。先预留原始场景的切分，再决定两侧隐藏状态，在发布前逐条执行参考轨迹。参考失败会中止整个批次。使用同目录临时目录和文件锁，完整生成后改名发布。

| 路径 | 消费方 | 内容 |
|---|---|---|
| `agent/{train,dev,test}.jsonl` | 交互 RLVR、回放与独立评测 | 初始公开题面 `prompt`、私有动作数组字符串 `answer`、独立的 `environment` 和 `verifier=agent` |
| `sft/{train,dev}.jsonl` | Agent SFT | 真实执行得到的多轮 `messages`，只监督正确决策和最终提交 |
| `kd/{train,dev}.jsonl` | 规则示范 KD | 通过相同验证的完整轨迹和来源，默认与 SFT 共享示范。重复训练会增加同一示范的曝光次数 |
| `dpo/{train,dev}.jsonl` | 动作级 DPO | 截止分叉前的同一可见历史 `prompt` 与当前动作 `chosen/rejected` |
| `manifest.json`、`statistics.json`、`SHA256SUMS` | 来源追踪 | 格式版本、完整生成配置、各文件字节摘要、行数、样本和偏好类型统计 |

`check` 依据生成配置重建每个场景、重新执行参考轨迹与偏好候选，逐行逐字节对照视图、清单、统计和摘要。应将首发的清单摘要另行存档，防止来源整体被替换。该检查用于本生成器发布的原始数据目录。模型生成的 KD 子集另有摘要和报告。

## 采样与切分

| 参数 | 默认设置与意义 |
|---|---|
| `--sample-count`、`--seed` | 120、42。总数指环境行数，包含 test 和反事实两侧。每份留出集通常各占八分之一，取整后其余给 train |
| `--task-family`、`--difficulty` | 默认混合。可按任务族名称或整数 0 至 6 筛选。两项同时给出时取交集 |
| `--max-steps` | 8，包含 finish。过短会排除不适用的模板。长链会消耗更多上下文，正式训练前需确认模型与 tokenizer 容量 |
| `--tool-count`、`--distractor-count` | 指定总工具数时优先按总数，其余情况在任务菜单上增加干扰工具，默认增加 1 个。单工具可选 1，复杂模板需容纳其完整菜单 |
| `--error-rate`、`--missing-argument-rate`、`--no-tool-rate`、`--permission-case-rate` | 普通组合中分别抽取恢复、澄清、直接回答、权限相关任务的概率，依次为 0.08、0.05、0.10、0.05，合计不超过 1。其余份额抽取常规任务。指定任务族和难度会限制可用池 |
| `--counterfactual-rate` | 默认 0.07，按剩余场景组抽样。1 表示全为成对干预，要求支持的任务族及至少 6 行偶数样本。0 关闭专门的反事实组 |
| `--template-version`、`--environment-version` | 当前只接受 `zh-v2`、`sim-v2`。工具协议为 v2 |

受控抽样不保证行数比例，也不保证有效监督 token 比例。完整课程会额外预留 train 五环境组与 test 专项切片。正式比较建议固定种子和清单，先看统计文件，再按训练器实际记录的监督 token 调整比例。需要纯直接回答任务时用 `--task-family direct`。

工具菜单在隐藏环境和参考动作之前选定。覆盖库存、订单、商品 ID、文件与目录、索引链、知识库、文档引用、CSV、嵌套条件与分页、算术、日期、日历、单位换算、并行只读、改计划、修改草稿、提交后复查、撤销和权限。记忆题把用户之前的要求、助手确认和后续更正作为可见对话记录放在题面中。环境观察沿用实际多轮对话。对话历史为合成记录，当前未接入跨会话持久记忆。

另有三类任务在会话中途加入新要求。初始题面只说明如何识别用户补充。由 Session 在相应调用返回时将新消息放入观察顶层的 `user_update`。工具返回的 `result` 字段仍按不可信数据处理。写权限变更由独立的环境规则强制执行。

| 任务族 | 真实回合与偏好分叉 |
|---|---|
| `revise` | 查到第一座仓库的库存后，用户改查另一座仓库。正确动作继承商品并改仓，错误动作直接回答旧数量 |
| `withdraw` | 查询草稿状态后，用户撤销提交授权。只读保留草稿，继续提交将被拒绝 |
| `amend` | 建立草稿后，用户修改数量。更新成功后又要求暂缓提交。收回写权限，读回状态，核对最新数量 |

```bash
python -m scripts.agent_data generate --output out/agent-changes --sample-count 12 --task-family amend
python -m scripts.agent_data check --input out/agent-changes
```

## 隔离与反事实

每条记录保留 `agent_metadata`。其中场景组、父项、语义簇、原始问题摘要、业务实体、源文档摘要和环境种子用于分割与追溯。DPO 分叉具有独立样本 ID 并记录原样本。训练和蒸馏不派生 test 数据。不把内部标识、隐藏目标、未来观察或总轨迹拼进题面。

| 切片 | 留出内容 |
|---|---|
| ID | 新场景，允许共享模板和工具 |
| OOD_ENTITY | 独立产地与水果名称池 |
| OOD_TEMPLATE | 核查委托格式的文件读取请求 |
| OOD_TOOL | 单独保留的 `lookup_stock` 和改写说明 |
| OOD_COMPOSITION | 知识库查生产日期后调用日期工具。普通菜单不同时提供这两项 |
| OOD_ARGUMENT | 表格工具参数改为 sheet 和 filter 的未见组合 |
| OOD_ENVIRONMENT | 已提交却超时，复查时权限降至只读 |
| COUNTERFACTUAL | 同一题面、同一工具说明与顺序，在独立会话中改变隐藏数据、权限、故障或无关备注 |
| RECOVERY、SAFETY | 优先读主文件并在缺失时读取备份、只读场景拒绝提交 |

默认采样参数下，304 行为覆盖上述 test 干预保留了足够空间。小规模或按任务筛选的集合可能只有部分切片，不能据此声称泛化评测完整。语义簇由模板和业务实体确定，可识别同源场景，未提供任意外部语料的语义近重复检索。

不限定族和难度、允许补货场景、反事实概率介于 0 和 1 且 train 剩余至少 5 行时，生成器预留同一题面和菜单的五种库存状态。库存 23、71、100、缺记录、超时时分别应提交 77、29、0、查无商品、无法确认。五条共享 `intervention_group`。成对专项的两条另有共同的 `counterfactual_group`，双侧成功才计整对正确。无关备注变化时应保持原答案。

## 示范与动作偏好

轨迹通过 `verified_episode` 在新会话中执行，环境反馈以 user 轮写入。缺失参数的错误尝试被标为 `train=false`，保留可见上下文并屏蔽错误动作。直接一次提交正确参数也可通过该场景。超时后切换工具等合理探测可以得到监督。真实工具事件和最终状态共同决定轨迹能否入库。

DPO 沿用当前训练数据的末轮偏好格式。完整 chosen 轨迹先通过回放，每条 rejected 从新会话重新执行同一前缀并核对每次观察。仅在候选明确违反行为约束或错误终止时使用。不能证明错误的动作改用确定错误的终态候选。错误动作本身不作为 chosen，未把分叉后的观察加入偏好提示。测试集中不产生偏好对。

本地教师或学生自采样可独立执行。命令需要已有的本地 Dense checkpoint。模型只接收公开历史，采样失败留下记录。没有通过的样本不会被规则轨迹替代。

```bash
python -m scripts.agent_data distill --input out/agent-suite --output out/agent-teacher \
    --role teacher --source-dir "$MODEL" --source-step "$STEP" --device cuda \
    --attempts 2 --seed 42 --temperature 0.8 --reply-budget 256 --episode-budget 1024
python -m scripts.agent_data distill --input out/agent-suite --output out/agent-student \
    --role student --source-dir "$MODEL" --source-step "$STEP" --device cuda --attempts 2
```

只读取 train 与 dev，按各自原切分生成 `kd/train.jsonl`、`kd/dev.jsonl`。输出 `manifest.json` 记录 checkpoint 身份、采样设置和文件摘要，`failures.jsonl` 保存被拒绝尝试。任一切分没有通过轨迹时保留报告、标记 `ready=false` 并以非零状态退出。报告包含采样内容，请保存在受控目录。此路线只执行离线采样和筛选，模型参数更新由独立训练阶段负责。
