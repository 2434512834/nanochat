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
