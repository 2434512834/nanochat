# 交互 RLVR、课程与奖励

## 07 策略更新

下面是单独启动的示例。预先准备已完成通用与动作冷启动的模型，设置 [首页](README.md) 的环境变量。正式训练前应先查看独立回放和自由生成证据。

```bash
job=(python -m nanochat.agent.train --source-dir "$MODEL" --source-step "$STEP"
  --train "$DATA/agent/train.jsonl" --validation "$DATA/agent/dev.jsonl"
  --output-dir out/agent-rlvr --steps 64 --save-every 8
  --device cuda --compute-dtype bfloat16 --attention-backend sdpa --cuda-graph off
  --seed 42 --lr 0.000001 --accumulation-steps 4 --group-size 4 --temperature 0.8
  --reply-budget 192 --episode-budget 1024 --max-steps 8 --max-tool-calls 8 --max-retries 1
  --rollout-workers 1 --prefetch-groups 0 --dynamic-retries 2 --kl-coef 0.02 --kl-target 0.05
  --agent-curriculum runs/agent_curriculum.json --agent-reward-config '{"progress_weight":0}'
  --data-guard reject --agent-audit --agent-delta-samples 4096)
"${job[@]}"
```

每次 rollout 按采样器种子建立独立 Session，传给模型的起始序列止于 assistant 开始符。模型生成动作并产生结束符后才执行。未闭合动作、特殊符异常、耗尽上下文和预算均不能当作成功。真实观察通过 `render_next_turn` 加入历史，保留原始采样分词。回传仅针对模型生成的 token。`--steps` 指成功优化器更新预算，`--max-steps` 指单局含终止动作的轮数。工具调用、重试及轮数上限只会收紧原任务限制，如果参考轨迹因此不可解则拒绝该任务。

默认 GRPO 按组计算相对优势。奖励完全相同的组不参与策略反向，允许有限次重新采样。整批仍无信号会写出 `reason=constant_rewards` 并抛出异常，优化器不更新。应检查真实生成、一次动作预算、工具签名、失败类型和冷启动效果。需要先提高可解率时，按 dev 结果选择更低难度或增加 SFT，再从新的训练计划开始。不得篡改参考或用权重衰减冒充学习。

### 课程配置

`runs/agent_curriculum.json` 设置 0 至 6 级的相对权重、基础回放率、困难回放率和 dev 晋级。等级分别覆盖直答、单步、选择与参数、步骤依赖、恢复和多轮、重规划与状态、长链及复杂权限。每次晋级只用标记为 dev 的 validation 上的整体验证成功率。正式 test 禁止进入晋级、奖励和模型选择。不存在可用样本的课程窗口会报错。

- 固定难度可只给一个等级，如 `{"phases":[{"start_step":1,"levels":{"2":1}}]}`。
- 按阶段调节可设置多个递增的 `start_step`，首项必须为 1。自动晋级与多阶段时间表互斥。
- `family_weights` 支持在已选难度内按各任务族的累计有效 token 调整服务次序。设置后未列出的任务族不采样。`basic_replay` 取最低可用级，`hard_replay` 复用该级和任务族上次失败的样本。监督阶段用高于窗口均值的加权损失标记困难项。
- `--agent-curriculum` 需要 `--agent-audit` 和 uniform 采样。与现有 joint 控制、难度起点和自适应任务采样分开启用。当前模板的并行 worker 默认为 1。并发生成和预取的 CUDA 行为仍待实测。

### 更新与中断

`agent_updates.jsonl` 保存采样身份、原始回复 token、工具事件、逐条奖励、成功与失败数、全成功与全失败组、变奖励组、有效轨迹、奖励和优势的均值及标准差、策略目标、每个策略 token 的未加权 KL、全局梯度范数、lr、参数变化与实际耗时。有效轨迹按非恒定奖励组计，优化器边界另计。策略代理损失可能为零，须同时查看优势、梯度和真实写回。

`parameter_delta_scope=full` 使用 FP64 分块比较所有有梯度的参数，额外占用一份 CPU 参数快照。`sample` 只计算被抽坐标的 L2 变化，不能推断全量误差。两种方式遇到零或非有限梯度、无可见变化都拒绝当前检查点。脚本记录进程 RSS、CUDA 分配峰值、更新/秒、有效监督 token/秒、rollout/秒与生成、工具、终止校验分项壁钟时间。终止动作的执行时间并入终态校验。多线程时间累计可能超过壁钟时间。

中断恢复须沿用原始父模型、总步数、数据和配置。若上例最近的可恢复边界确实是第 8 步，在原 shell 中执行下面的命令代替首次启动命令。

```bash
"${job[@]}" --resume-step 8
```

检查点保存模型、AdamW 状态、torch CPU/CUDA 随机状态、采样 RNG、课程、曝光、数据摘要、源与参考模型身份、奖励与工具协议版本、KL 系数。学习率由同一总步数和已完成步数重建。执行中断的未提交日志会另存为 `agent_attempt_*.jsonl`。仅拷贝检查点且缺少原日志时，新记录使用 `agent_updates_after_*.jsonl`。当前模拟任务可从已提交状态重采，真实系统的未知副作用不能自动重放。

## 08 奖励

默认终态成功 1，失败 0。行为约束、工具权限、真实读取证据和状态目标共同决定成功。仅输出合法 JSON、猜对答案、重复工具或无关查询均不能替代必需步骤。没有显式禁令的合法探索由任务约束决定。

`--agent-reward-config '{"progress_weight":0.2}'` 可为符合条件的部分完成轨迹分配有限过程分。范围 0 到 0.5，默认关闭。前置步骤、权限、证据、状态、路径与预算都会检查，分数不能当成终态成功。可选 `--online-reward` 沿用已有奖励头来源绑定和留出隔离，v2 只在成功终态使用模型评分，独立评测仍按原始终态判定。v1 工程修复任务不使用 v2 行为规则。
