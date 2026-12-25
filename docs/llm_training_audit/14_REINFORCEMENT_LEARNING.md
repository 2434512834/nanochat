# 偏好和策略数学

设 ℓ 为未屏蔽回答 token 的条件 logp 之和，L 为其长度，Δ 为胜者减负者。下表引用原论文并注明实现差异。

|方法|公式核对与仓库位置|结论|
|---|---|---|
|[DPO](https://arxiv.org/abs/2305.18290)|stage_objectives 与 preference.py 计算 −log σ(β Δ(ℓπ−ℓref))。固定参考，回复求和，长度会影响边际|FP64 值与 gradcheck PASS|
|[IPO](https://arxiv.org/abs/2310.12036)|本实现 (Δ((ℓπ−ℓref)/L)−1/(2β))²|按长度变体，值和导数 PASS，论文全流程 PARTIAL|
|[SimPO](https://arxiv.org/abs/2405.14734)|−log σ(β Δ(ℓπ/L)−γ)，无参考|FP64 值与导数 PASS|
|[PPO](https://arxiv.org/abs/1707.06347)|policy.clipped 取 −min(rA,clip(r,1−ε低,1+ε高)A)，r=exp(logπ−logπ旧)。数值保护截到 ±20|有策略裁剪，完整价值网络和 GAE MISSING|
|[DeepSeekMath / GRPO](https://arxiv.org/abs/2402.03300)|advantages 对组内奖励中心化并除总体标准差，下限 1e-6。基础 backward_group 用整答 logp 求和。高级 policy_update 另含旧策略、逐 token 比值与参考策略|不能把两条分支均称完整 GRPO|
|[RLOO](https://arxiv.org/abs/2402.14740)|A=(r−组均值)G/(G−1)，G>1。测试两值给 ±3|优势 PASS，完整复现 NOT VERIFIED|
|[DAPO](https://arxiv.org/abs/2503.14476)|高级路径不对称裁剪、跳过或重试恒奖组、按全局动作 token 归约。未确认论文全部超长惩罚与数据配方|PARTIAL|

多轮只计动作，观测与 prompt 屏蔽。多 epoch 在首次更新前冻结旧 logp，单轮使用当前值 detach。KL 项令 d=clip(logπref−logπ,±20)，采用 expm1(d)−d 的样本近似，不能当作全词表精确 KL。按任务归一时优势尺度和逐组标准化不同。token 模式除全局动作数，mean 模式先轨迹平均再除有效轨迹数。EP 补齐通信次数，补齐项不贡献监督。

正式联合配方回复 256、组 8、策略复用 2、最大 lag 1、KL 初值 0.01、目标 0.02、回合折扣 0.95。第 201 轮从 4:2:2:2 改均匀。500 轮与回复上限没有长推理收敛证据。新计数将初始、重采、有效组和策略复用分开，恒奖组拒绝更新。受控测试采样 6、有效 4、实际策略更新 4，不能据此推断真实策略变强。

建议先验首答、组内方差、域内 KL 与截断率，再以等生成总额比较不同组大小和回复上限。优先测现有路线，无须同时串联 PPO、GRPO 和 DAPO。
