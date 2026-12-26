# 14 偏好优化、可验证奖励与多轮强化学习

## 审计基线

以 main 的 ce3656fa8eedbbd4c56006c91279eadbd35d64ea 及保留的本地改动为起点，只读核对正式清单、训练与采样调用链、恢复和相关测试。本文没有修改、运行训练或测试代码。执行证据由本轮总验收单列。旧 [算法审计](../llm_training_audit/14_REINFORCEMENT_LEARNING.md)、[GSM8K 诊断](../训练方法/rl_diagnostics.md)、[联合训练说明](../训练方法/joint_rl_control.md) 仅作对照。

**端到端模型效果为 BLOCKED。** 有可执行的偏好优化、组内优势、可验证奖励和联合任务控制分支。尚无本轮真实独立任务上有效策略更新、泛化改善及保持原有能力的证据。未启用任何新的正式训练阶段。

## 实际调用链

- [training_cycle](../../scripts/training_cycle.py) 把 joint 与 agent 映射到 rlvr。joint 增加 mixed 验证器，控制器还需显式 --joint-policy。agent 要求步骤并启用 mixed。只填写阶段名不能开启所有高级选项。[stage_pipeline](../../scripts/stage_pipeline.py) 根据阶段分发。
- [formal_cycle.json](../../runs/formal_cycle.json) 中 joint 模板安排了数学、科学、逻辑、证据四个池，组大小 8，累积 4，策略轮次 2，最大策略差 1，额外重试 2，参考 KL 初始系数 0.01，目标 0.02。保留检查每 10 步，另有总体及四域验证下限。agent 模板单轮预算 192，总预算 1536，组大小 4。模板数值只说明配置意图，不表示已运行或达标。此 joint 段没有自动奖励头。
- [chat_dpo](../../scripts/chat_dpo.py) 和 [rlvr_train](../../scripts/rlvr_train.py) 分别调用 [stage_train.main](../../scripts/stage_train.py) 的 dpo 与 rlvr 模式。阶段入口负责来源检查、分割审计、采样、梯度同步、裁剪、提交、保存、恢复和可选能力保留门槛。
- [rollout](../../nanochat/rollout/__init__.py) 生成回复、检查终止和环境、应用验证器及可选 [冻结奖励头](13_REWARD_MODEL.md)。多轮动作标签参与损失，提示和环境观察被屏蔽。[policy_update](../../nanochat/training_routes/policy.py) 负责高级路线，前几轮在函数内部提交，最后一轮由 stage_train 提交。故一个采样 step 可能对应多次真实优化器更新。
- [chat_rl](../../scripts/chat_rl.py) 独立执行 GSM8K 二元奖励训练。该入口的探针和窗口指标未自动接入通用 RLVR。[qwen_grpo](../../scripts/qwen_grpo.py) 是另一条基于乘法生成、旧策略概率和两轮裁剪的专用路线，不能作为原生 D32 的验收结果。

## 算法与阶段限制

令 ℓ 为回答动作 Token 的 logp 之和，L 为各自有效长度，Δ 为 chosen 减 rejected。公式按当前 [preference_loss](../../nanochat/training_routes/preference.py)、[group_advantages](../../nanochat/training_routes/advantages.py) 和 [policy](../../nanochat/training_routes/policy.py) 记录。

|路线|实际行为|边界|
|---|---|---|
|DPO|固定参考，损失为 −log σ(β Δ(ℓ策略−ℓ参考))|回答长度会影响总边际。在线选对要求两个不同、完整且分数不同的回答。|
|IPO|以长度归一后的策略和参考差计算 (Δ((ℓ策略−ℓ参考)/L)−1/(2β))²|按本仓库的长度变体单独评估。|
|SimPO|−log σ(β Δ(ℓ策略/L)−margin)|目标无需参考策略。在线奖励打分仍可能加载源模型。|
|GRPO|组内中心化，除以总体标准差，下限 1e−6|基础模式对整答动作 logp 求和。按任务归一化时可改为组内中心化再使用任务尺度。|
|RLOO|组内中心化后乘 G/(G−1)，G 大于 1|是留一基线的优势实现，与完整训练配方分开核查。|
|DAPO 风格|默认两轮策略优化、一次动态重采，采用不对称裁剪和全局动作 Token 分母|不宣称实现全部超长惩罚。experiments/rl_overlong.py 中离线塑形、过滤实验不自动影响此训练。|
|RLVR|可选单任务或 mixed 验证，支持 center、grpo、rloo、dapo。基础分支按全部取样组归一，高级分支丢弃恒奖组后归一|不能直接比较两个分支的组通过率、梯度尺度或样本成本。|
|PPO 可选方向|现有高级策略损失使用负的 min(rA, clip(r)A)，r 为新旧 logp 差截在 ±20 后取指数|未找到完整价值网络、回报估计与 GAE 训练入口。单轮旧 logp 来自当前值 detach，比率为 1。|
|过程与结果奖励|规则过程分、整答分、可选冻结过程或结果头|过程头取累计前缀的最低分。不能证明步骤因果关系，详见奖励文档。|
|多任务与多轮 Agent|[joint](../../nanochat/training_routes/joint.py) 设置任务权重、难度档、风险与成本价格、按任务调 KL。可用 --turn-discount 折扣终局优势|任务目标是软约束。多轮没有学习独立的步骤价值函数。交互式环境与固定动作序列的验证方式不同。|

### 无信号与异常路径

全相等奖励先消去公共偏移，避免浮点均值舍入使常量组留下伪优势。非有限分数仍应触发错误。基础 RLVR 全局无活跃组时在提交前报错，高级分支按 dynamic_retries 重采并在耗尽后拒绝零信号批次，也拒绝零有效策略 Token。GSM8K 会跳过无混合组或无采样动作的窗口，分别记录尝试和成功更新。连续次数达到上限时保存边界并退出。未完成的尝试不能计为成功更新。

**原始正确率与训练奖励必须分开统计。** 普通在线奖励可以给未通过者不同加分，联合模式的成本、风险或过程分也能使全错组异分。最终奖励恒定时的保护不能阻止所有原始全错组更新。首轮建议冻结任务难度，先用独立验证器建立未塑形基线。不要把有非零优势视为模型已学习，仍要检查梯度、参数写入和独立评测变化。

## 十五项监控审查

以下说明日志中能读到的数值与建议补采的值。不能用标签相近的字段替代不同统计对象。

|指标|已有观测与缺口|
|---|---|
|Reward Mean|GSM8K 记录 reward。联合控制器保存每任务累计 mean。通用 RLVR 缺少统一的逐窗口原始、塑形双均值。|
|Reward Standard Deviation|GSM8K 提供 reward_population_variance 和平均组内方差 reward_group_variance，二者分母不同。联合 scale 是含 0.05 下限的累计尺度，仍需单独报告当前窗口标准差。|
|Active Groups|基础和高级路径有 active_groups。高级 sampled_groups 含重试，GSM8K 为 mixed_reward_groups。建议同时保留去重题数与尝试数。|
|全正确组比例|GSM8K 用 full_reward_groups 除 reward_groups。通用路径缺原始全正确组数。|
|全错误组比例|GSM8K 用 zero_reward_groups 除 reward_groups。通用路径应在奖励塑形前按独立验证器统计。|
|无效奖励比例|非有限奖励会终止更新，联合有 risk、conflicts、suspicious、loops。错误答案、格式无效、超时与验证器自身故障仍需独立分母。|
|KL Divergence|高级路径在启用参考时报告末轮 kl，按采样动作估算 expm1(d)−d，d 为截断后的参考减策略 logp。参考关闭时的零值不代表已测 KL。GSM8K 可选固定前缀的完整词表前后 KL。|
|Entropy|通用路径未统一输出。建议仅在有效动作位置抽样计算完整分布熵，注明词表、温度和采样频率。|
|Clip Fraction|已有 clipped 运算，缺少按动作统计的越界率和实际裁剪生效率。后者还取决于优势符号。|
|Importance Ratio|高级分支内部求 r，未统一输出其均值、分位数、极值与数值钳制次数。需逐策略轮次统计。|
|策略版本差异|联合日志 policy_lag 为 policy_epochs−1，--joint-rollout-audit 可记录 policy_version。队列核对请求和快照版本，配置上限不能替代实际版本轨迹。|
|Response Length|GSM8K 有 mean_generated_length 和分位数。联合 cost 是整条轨迹动作量除以单轮预算，多轮可以超过 1。需另报每轮和每回合长度。|
|截断率|GSM8K 有 truncation_rate、stop_length 和按停止原因拆分的正确率。高级 RLVR 需单列回复上限、回合上限与环境失败。|
|Effective Policy Tokens|高级 policy_tokens 统计活跃组内未屏蔽动作，可能包含零优势轨迹。基础预算只计非零优势轨迹。GSM8K 单列 mixed_group_sampled_tokens 和 forced_tokens。需要明确是否计零优势和重复策略轮次。|
|实际参数更新量|GSM8K 可选 sampled_parameter_update_ratio 为代表性样本。通用路径的 successful_updates 是计数，缺完整更新范数与相对更新率。|

启用 --min-active-trajectories 时，stage_training.budget 分开保存 sampled_trajectories、active_trajectories、policy_tokens、optimizer_update_tokens 和 successful_updates。重复使用同一采样只增加优化计算量。最终活跃轨迹不足会拒绝通过。该门槛无法单独验证质量改善。

## 动态决策和下一轮验收

|触发条件|建议动作|现有自动化边界|
|---|---|---|
|同一领域原始全错|先抽查答案和验证器，再降低难度或用已审查示范补监督|已有三档采样与重试，未自动启动 SFT。|
|原始全对|提高难度并保留固定回归题|课程上限和任务档权重可调整，没有按单组自动升级。|
|部分正确|验证有效动作和奖励差，再执行策略更新|已有无信号保护，仍需核对真实参数写入。|
|验证异常|停止相关批次，保存失败原因并复查验证器|非有限奖励中止。部分规则异常被记为零分，应另做盲审。|
|候选有正确答案但最终未选中|固定候选集比较排序器，分开统计候选覆盖率与最终命中率|在线 DPO 可排序，未形成自动校准闭环。|
|频繁截断|按难度检查回复和回合上限，在等生成预算下独立调整|已有预算与部分日志，未自动扩大训练预算。|

后续在 WSL Linux 先核对偏好损失、常量组、失败前零提交、重复采样、重启、跨轮观察掩码与保留门槛。以下为复现入口，本次文档审查未执行。

```bash
.venv/bin/python -m pytest -q tests/test_lifecycle_budget.py::test_preference_and_policy_fp64 \
  tests/test_review_dpo_pair.py tests/test_group_advantages.py tests/test_reward_system.py
.venv/bin/python -m pytest -q tests/test_joint_control.py tests/test_chat_rl_diagnostics.py \
  tests/test_chat_rl_state.py tests/test_chat_rl_entry_smoke.py tests/test_rl_stage_source.py
.venv/bin/python -m scripts.rl_audit
```

真实单卡验收应在另行授权后，从同一来源和隔离数据开始，固定生成预算，比较仅验证器、仅成功样本奖励、联合控制三组。保留动作掩码、每次有效更新的前后权重和优化器摘要、KL、采样版本、失败及跳过记录。检查连续运行和独立重启后的 RNG、采样器、任务控制器、KL 系数、累计计数和下一批轨迹。固定盲测集同时报告解题率、误拒、工具结果、跨域遗忘和单位生成成本。只读轨迹可能含可逆 Token 和敏感文本，需隔离访问。
