# 最终验收

正式训练 **BLOCKED**。PASS 限当前功能或列明测试形状，未完成的真实质量验证不外推。

|技术模块|修改前|修改后|实际验证|剩余问题|优先级|
|---|---|---|---|---|---|
|奖励隔离|自动与导入来源未统一审计|问题清单、父模型、头摘要核验|PASS，重合拒绝|近义改写和外部清单可信度|P0|
|SFT 来源|可能复用错误父模型|核对原祖先及恢复链|PASS，错父拒绝|旧链缺档停止|P0|
|MID|700 窗口，回放可代主源|显式总量、主量、覆盖和整窗|PASS，双进程|生产配额未校准|P1|
|策略与奖励|轨迹复用口径不清|有效组门槛、Brier、ECE|PARTIAL，恒奖拒绝|真实策略未更新|P2|
|忠实度|缺匿名分维度复核|八维错误和九类事件|PASS，答卷校验|无真人评分|P2|
|诊断|逐组读回|同设备合并|PASS，A800 2.397 → 0.972 ms|整步 NOT VERIFIED|P3|

|训练阶段|代码完整性|数学正确性|正式接入|恢复验证|能力验证|
|---|---|---|---|---|---|
|Tokenizer|PASS|PARTIAL|PASS|NOT APPLICABLE|NOT VERIFIED|
|BASE|PASS|PARTIAL|PASS|PASS|NOT VERIFIED|
|Indexer|PARTIAL|PARTIAL|PASS|NOT VERIFIED|NOT VERIFIED|
|MID / CPT|PASS|PARTIAL|PASS|PARTIAL|NOT VERIFIED|
|SFT|PASS|PARTIAL|PASS|PASS|NOT VERIFIED|
|冷启动|PASS|PARTIAL|PASS|NOT VERIFIED|NOT VERIFIED|
|蒸馏、DPO|PASS|PARTIAL|PARTIAL|PARTIAL|NOT VERIFIED|
|奖励模型|PARTIAL|PARTIAL|PARTIAL|NOT APPLICABLE|NOT VERIFIED|
|联合 RLVR、Agent|PARTIAL|PARTIAL|PASS|PARTIAL|BLOCKED|
|自我提升|PARTIAL|PARTIAL|PASS|NOT VERIFIED|BLOCKED|
|独立综合评测|PARTIAL|NOT APPLICABLE|PARTIAL|NOT APPLICABLE|BLOCKED|

## 对 19 个问题的答复

1. 能从零训练并在受控条件下串联多个阶段。面向通用文字能力的完整验收仍 BLOCKED。
2. 词表、BASE、七段 CPT、SFT、冷启动、序列蒸馏和 DPO 有实际训练实现。Indexer 验到参数更新。
3. 过程奖励、通用偏好反馈、Agent、推理迭代、开放评测和多机训练为部分能力。部分外部基准仅接收报告。
4. 主链未见完整 critic + GAE 的 PPO、全参数独立通用奖励骨干、原生跨模型权重合并和剪枝闭环、弹性重分片等。
5. evidence_train、可选蒸馏与 DPO、IPO、SimPO、RLOO、DAPO 风格路径及独立 chat_rl 不属于默认必跑序列。
6. 复现了历史 DSA 无筛选行的代理梯度干扰。新模型已有逐行处理，旧权重兼容保留。未确认新的偏好核心公式错误。长度归一 IPO、KL 样本近似、策略变体与论文差异见 [公式](14_REINFORCEMENT_LEARNING.md)。
7. 旧 MID 上限不足以保证覆盖。固定 32 步 Indexer、500 步 SFT、100 步冷启动、256 回复预算和 20 步 Agent 缺独立收敛依据。无需擅降中文门槛。
8. 已整改 2/2/3/3 项，依次对应 P0 至 P3。根因和未关闭风险见 [登记](05_BUG_AUDIT.md)。
9. 合并预算参数读取、置换重建和测试数据生成，未贸然删除兼容分支。
10. 将每组两次标量读取合成每设备一次回传。覆盖统计复用行末端及采样顺序。
11. 仅采样函数有同条件速度对照。整步和 D32 吞吐未验证。
12. 等长复制有旧策略与现有 visible 的同种子证据。此次新增功能没有已证明的模型提升。
13. 正式放行 BLOCKED。
14. 可生成 D40 约 3.35B 计划，扩大训练需先通过真实恢复、显存和并行验收。未证明 7B 至 100B+。
15. 仍缺可靠数据谱系、动态配比、独立奖励标注和校准、真实多轮策略迭代、语义隔离和跨机状态恢复。
16. 可明确的是本项目在公开可复现的推理、反馈、扩展和独立测试方面缺证据。不能推断闭源实现或量化能力差距。见 [公开资料](04_GAP_ANALYSIS.md)。
17. 目前不优先增加 Attention。先在匹配 FIM、参数量与计算量的前提下比较 DSA 和稠密 GQA。
18. 优先补独立奖励验证、事实与不确定性训练、困难样本再训练及保留集验收，保留互斥策略选项。
19. 优先处理 D32 数值和恢复、隔离环境及独立评测、中文 BASE 与 MID 定标、同权重泛化、真实反馈策略闭环。

## 任务边界

已执行入口与依赖审计、实际整改、独立短测、全套回归尝试和失败项复查。未逐行证明全部研究实现，没有完成所有阶段的逐事件 Token/FLOPs 账本、独立大型奖励网络、所有分布式能力、正式长训和人类评审。没有上传新权重、修改正式训练数据或将局部验证当作放行。
