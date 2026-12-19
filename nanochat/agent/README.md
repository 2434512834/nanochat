# Agent 训练环境

从 WSL Linux 的项目根目录使用。每条候选轨迹独享一份虚拟工作区，模型每轮只提交一个 JSON 对象。环境将执行结果或错误加入下一轮上下文。动作由策略选择，正确性由最终状态和独立检查决定。训练掩码排除观察 Token。达到步数上限、超出上下文或错误提交都会结束该轨迹。

## 回放、评测、训练

```bash
.venv/bin/python -m nanochat.agent nanochat/agent/examples/train.jsonl --replay
.venv/bin/python -m nanochat.agent nanochat/agent/examples/validation.jsonl --replay

.venv/bin/python -m nanochat.agent nanochat/agent/examples/validation.jsonl \
  --source-dir checkpoints/cold --source-step 100 --device cuda

.venv/bin/python -m nanochat.agent.train \
  --source-dir checkpoints/cold --source-step 100 --output-dir out/agent \
  --train nanochat/agent/examples/train.jsonl \
  --validation nanochat/agent/examples/validation.jsonl \
  --device cuda --steps 10 --joint-policy --turn-discount .95 \
  --group-size 8 --reply-budget 256 --dynamic-retries 2
```

回放检查样例是否可解。评测模式只提供题面和此前工具反馈，隐藏目标和参考轨迹。训练前请更换实际路径、训练集和独立验证集。示例适合检查流程。模型若尚未掌握工具格式，建议先用通过验收的多轮消息做监督训练。RLVR 会拒绝整批奖励无差异的更新。

## 工具协议

例如先发送 `{"tool":"test","path":"main.py"}`，根据实际失败反馈发送 `{"tool":"edit","path":"main.py","old":"a-b","new":"a+b"}`，重新测试后用 `{"tool":"finish"}` 提交。公共测试失败时工具调用本身可以成功，需读取 result.passed。finish 一经提交立即结束，不返回隐藏用例内容。

| 环境 | 工具及参数 |
| --- | --- |
| 虚拟文件 | list，read(path)，write(path,text)，edit(path,old,new)，move(path,to)，delete(path) |
| Python | python(path,function,args) 在新隔离进程执行单个受限函数 |
| 单元测试 | test(path) 执行 public_tests，提交时独立执行 goal.tests |
| 数据分析 | stats(table,column) 或 stats(path,column)，后者读取虚拟 CSV |
| 文档 | document(id,start,count) 按行分页，read 也支持 start、count |
| 模拟检索 | search(query) 按空格分词，返回匹配词数排序的前五行及来源 |
| 数据库 | sql(query) 对初始 tables 快照执行受限只读 SELECT，最多返回 50 行 |
| 多工具协作 | 在同一环境启用多个工具，共享工作区与观察历史 |

仅允许 environment.tools 列出的工具以及 finish。题面需说明可用工具和参数。环境使用 interactive=true，max_steps 限制在 1 到 256。answer 是供验证器回放的 JSON 动作数组字符串。goal 可要求 answer、files、absent、tests、required 和 evidence。evidence 是由文档 ID 与零基行号组成的数组，引用必须已通过检索或阅读获取。工具清单只要求实际调用成功，不强制参考答案的调用顺序。参考 examples 下的 JSONL。

## 隔离和限制

- 文件操作只处理内存中的相对路径，不映射宿主目录。最多 128 个文件，每个不超过 65536 个字符，总计不超过 262144 个字符。edit 必须唯一匹配。
- Python 与 SQL 依赖 Linux 的 /usr/bin/bwrap、prlimit、/usr/bin/python3 和 SQLite。隔离进程清空环境变量，使用独立命名空间，限制 CPU、内存、文件描述符与运行时间。没有可用隔离环境时拒绝运行。仅使用经过审核的环境定义。
- Python 支持单函数和有限内建函数，不支持导入、属性访问、任意脚本或项目级 pytest。虚拟文件中的代码通过标准输入传入，模型不能访问宿主路径。数据库每次查询重新构建，写入语句被拒绝。
- 文档和搜索只使用任务内资料，不联网。观察上限为 4096 个字符，还须适配模型上下文。文件、测试和资料均由数据集提供。
- 旧版状态图和脚本式 agent_steps 继续可用。旧入口 scripts.agent_train、nanochat.rollout.trajectories、nanochat.rewards.sandbox 保留兼容导入。

## Git 仓库任务

在 WSL 使用 Git、bubblewrap 和已安装的离线工具链。以下例子针对 nanochat 历史提交，任务是修改分页上限并保留越界检查。仓库路径、受信任的构建指令和可写范围由任务提供者选择，模型只获得题面与工具反馈。

```bash
export NANOCHAT_BUILD_BUNDLES="$HOME/.cache/nanochat/build-bundles"
out=$(mktemp -d)
python -m scripts.repository_task . nanochat/agent/examples/git_repair.json "$out/task.jsonl" \
  --git-ref 95d7fdf075ce04b5fae117cd1f9926d4681680e3
python -m nanochat.agent "$out/task.jsonl" --replay \
  --patch-dir "$out/reference" --report "$out/replay.json"
python -m nanochat.agent "$out/task.jsonl" --source-dir checkpoints/cold --source-step 100 \
  --device cuda --patch-dir "$out/model" --report "$out/model.json"
```

在对应基准提交的干净工作树中运行 `git apply --check "$out/model/00000.patch"` 检查通过任务导出的补丁。执行器不会自动应用补丁。报告的 mode 区分参考回放与模型推理，只有 model 能反映模型能力。输出路径须为新文件。执行日志含源码片段，应妥善保管。

### 接入其他仓库

- 将第一个参数换为本地仓库，指定 --git-ref HEAD 或固定提交。只导入提交中的普通文件，忽略工作区改动。默认导入全部，建议用任务顶层 include 数组列出审核过的文件或目录，例如 ["src", "tests", "Makefile"]。排除密钥、答案、任务定义和隐藏测试。拒绝符号链接、子模块、.git 和 .env 前缀路径。需要离线依赖时可在 environment.build.bundle 指定 scripts.build_bundle 安装的依赖包，不得含 project 目录。
- environment.editable 指定快照中现有文件或目录，目录内允许创建文件。模型可用 list、read 和 repo_search 搜索只读区域，用 edit 或 write 修改授权范围。repo_search 使用区分大小写的字面量 query，可选 prefix 与从零开始的 start，每页至多 5 条，next 非空时可继续。行号从零起算。新快照不支持 move 或 delete。
- environment.build 提供公开命令，environment.goal.build 提供独立验收命令和期望输出。测试在隔离临时目录中运行，修改后需重跑 repo_test，finish 时检查非空变更和隐藏测试。只有通过才导出补丁。对未知仓库应先审核内容和测试方式，隐藏命令与被测代码共享沙箱，不能保证对抗恶意作弊。
- 自主推理可删除 actions。提供 actions 时打包器先验证参考动作，每个动作只允许一个 JSON 对象。长交互在推理时优先保留题面和最近完整的动作与观察，最小上下文仍需容纳题面、最近一轮和新回复。
- 当前快照上限 1.5 GiB，构建临时目录 2 GiB，单次构建超时 150 秒。可搜索 UTF-8 源码单文件上限 2 MiB，修改层最多 2048 个文件、单文件 524288 字符、合计 8388608 字符。更大的项目可按子目录打包。快照按 SHA-256 存放，首次访问建立会话索引，后续读取复核单文件摘要，每次构建前复核整包。
