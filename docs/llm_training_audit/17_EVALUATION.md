# 五类数据与晋级

训练集更新模型，验证集选轮及稳定性，训练探针决定晋级，严格开发集选候选，最终保留集只评锁定 ID。后两者不得回流调参。优先保留真实失败，不修改正式阈值。

|阶段|当前实际判断|缺失证据|
|---|---|---|
|Tokenizer|绑定词表并往返中文与 ASCII|覆盖率与多语压缩阈值|
|BASE|val_bpb_change < 0，同一验证指纹|知识、续写与多种子稳定性|
|Indexer|attention_mass ≥ 0.5|Recall、主模型保持|
|MID|validation_loss_change ≤ 0，回放最大增加 0.02，新增预算|独立域准确率和连续遗忘|
|SFT 及以后|中文基础 0.60，多轮 0.50，最大退化 0.02|正常结束、重复、事实与开放盲评|
|冷启动、蒸馏与偏好|另有阶段验证门槛，插入的蒸馏与 DPO 要求损失不增加|步骤、域外、等长胜率|
|联合与 Agent|联合验证 0.35 及分域门槛，Agent 0.25。可另设有效轨迹下限|真实组方差、KL 稳定性与独立正确率|
|最终|严格候选、协议和样本清单，开发选择后冻结|真实 22 项结果 BLOCKED|

复核 training_cycle.promote，规则命中时记录 chat_thresholds_passed 并以 assess_stage 决策。当前正式配方已配置 BASE、Indexer、CPT，未发现它们都要先过 60% / 50% 的问题。--stage-promotion 可以传入自定义规则。没有对应规则的自定义计划仍要检查，尤其不要把 CPU 冒烟的阈值带入正式计划。

严格 22 项按 eval/strict_run 分开。语言项 BPB、验证损失。本地题型 C-Eval、CMMLU、MMLU-Pro、GPQA Diamond、GSM8K、MATH、AIME、BBH、事实问答、不可回答、RULER。外部逐题报告 HumanEval、MBPP、LiveCodeBench、SWE-bench Verified、IFEval、LongBench、BFCL、Terminal-Bench、中文多轮。MMLU 独立模块不在严格 22 项。许可和外部执行环境未验完。没有第三方成绩。

身份审计覆盖规范化问题、group / parent / sample 标识、分片与协议摘要。eval/near_overlap 是进一步筛查入口。仍需生成按模板、家族、实体、数值、结构、领域和时间留出的固定清单，独立复核语义近似。将原题、换值、换描述、新结构和跨域迁移分开，另测写作、中文语义、多约束和长距离绑定。开放样本见 [盲评](15_ALIGNMENT.md)。
