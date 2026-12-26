# 多任务可验证强化学习

入口为 `scripts.rlvr_train`，也可把参数放在 v2 清单的 rlvr 或 joint 阶段。原有 `scripts.chat_rl` 继续用于 GSM8K。WSL 中使用项目虚拟环境和锁文件，JSON Schema 依赖 jsonschema。代码测试还需 Linux 的 /usr/bin/bwrap、/usr/bin/prlimit 和 /usr/bin/python3。

## 数据

[13 类 JSONL 样例](../../runs/rewards.example.jsonl) 演示输入约定，仅用于检查格式。以不同的题目建立训练集和验证集。使用 --verifier mixed 时每行要有 verifier。prompt 与 answer 是纯文本，也可以给出以 assistant 结尾的 messages。environment 包含验证条件，不拼入模型输入。模型只能看到用户消息与显式提供的上下文。difficulty 范围是 0 到 1，默认 0。

| verifier | 判定方式 |
| --- | --- |
| exact / numeric_last | 规范化文本匹配或最后一个十进制数 |
| math | 用分数比较一元 x 多项式系数，支持常数除法和 0 到 12 的整数幂。长度、质量、时间分别换算到 m、kg、s，百分数转为无量纲。atol 使用基本单位，rtol 相对于参考值 |
| logic | JSON 赋值须符合 domains 和 constraints 中的 lt、le、eq、ne 关系 |
| code | 每条 tests 在独立进程执行单个 Python 函数，参数为 JSON 数组，在外部比对 expected |
| instruction | 同时满足 contains、exclude、prefix、suffix、min_chars、max_chars、lines 等规则 |
| json | 默认结构相等，指定 schema 时按 Draft 2020-12 验证。拒绝重复键和含外部或内部引用的 schema |
| tool | 精确匹配 call，并执行内置 add、subtract、multiply 或 lookup 校验 result，不调用外部服务 |
| conversation | remember 中的事实必须同时出现在指定用户轮次和回复中，排除 contradictions |
| fact | answer、source、quote 三字段，答案须与标注一致并在引用原文中出现。只检查摘录关系 |
| agent | JSON 动作列表驱动有限状态机，结束时到达 goal。还可给任意任务加 agent_steps 进行逐轮动作与观察交互 |
| process | 逐行匹配每一步允许的文本，按连续正确前缀的比例给训练分，整条通过才计评测正确 |
| preference | 与 votes 中获得过半票的回复一致，票来自数据提供方。需要泛化到新措辞时可使用学习型奖励头或 DPO |

训练前检查参考答案是否满足新验证器。固定评测套件用 metric 代替 verifier，保留已有的 messages、id、slice 等字段，省略 scoring_rule 可使用对应默认规则。教师拒绝采样支持同一套单轮验证条件。混合验证集的输出包括 verified_accuracy 和各验证器的 verified_accuracy_名称。

代码验证只支持受限函数，不允许 import、属性访问或外部工具。限制 CPU 时间、地址空间、文件与进程，隔离网络及工作区。每个案例重新启动解释器，只有输入参数传进运行器。缺少隔离能力会中止，不降级到宿主执行。只使用受信任的验证配置和单元测试，隔离不代表可安全运行任意不可信程序。

## 在 WSL 中运行

以下命令需要已有模型目录、匹配的步数和两份独立的 JSONL。小模型建议先用默认 GRPO，检查同题采样能否产生不同奖励。

```bash
.venv/bin/python -m scripts.rlvr_train \
  --source-dir outputs/model --source-step 500 \
  --train data/rl/train.jsonl --validation data/rl/val.jsonl \
  --output-dir outputs/rl-mixed --steps 100 --save-every 10 \
  --verifier mixed --advantage dapo --group-size 8 \
  --accumulation-steps 4 --policy-epochs 2 --dynamic-retries 1 \
  --clip-low 0.2 --clip-high 0.28 --normalize-tasks \
  --kl-coef 0.02 --kl-target 0.01 --difficulty-start 0.25 \
  --max-repeat 4 --rollout-workers 2 --prefetch-groups 2
```

- --advantage 支持 center、grpo、rloo 和 dapo。DAPO 风格选项默认每批更新两轮、全组同分时重采一次，按有效回复 Token 总数归一。每个外层 step 可包含多次优化器更新。固定旧策略的选中 Token 对数概率，分别限制上下比例。单次更新没有第二轮产生的策略差异。
- --length-mode sequence 对每条序列求和后按样本数平均，mean 先除以各自长度，token 按全部有效 Token 数平均。DAPO 固定使用 token。
- --dynamic-retries 为同题无差异组的额外采样上限。高级路径丢弃最终无差异的组，所有进程均无信号则停止。active_verified_fraction 只统计保留的组。验证准确率使用全部验证样本。
- --normalize-tasks 按验证器汇总本次更新的有效组，在进程间同步标准差，组内保留居中或留一基线。--difficulty-start 线性扩展允许的难度上限，使用 uniform 采样，每个开启的任务池都要有可用的简单样本。
- --kl-coef 默认为 0。设为正数时加载固定源模型参考策略，按采样 Token 估计 KL。--kl-target 大于 0 时更新系数并随优化器保存。恢复时保持原参数并添加 --resume-step。
- --max-repeat 默认 0，设正数后过滤重复行过多、伪造助手边界及部分不可见控制字符。学习型奖励不能把验证失败改成验证通过。
- --rollout-workers 控制组内并发，--prefetch-groups 控制在途组数。更新前等待同一版本采样完成。多进程可用 torchrun 加 --parallel data。不是跨策略版本的离线回放。
- 上述参数是实验起点。建议固定验证集，分别比较各任务准确率、采样组数、有效组比例、长度和 KL，再决定是否使用新的更新方式。
