# Phase 14 验收矩阵

工程验收列只评价该行列出的数据、监督、训练或评测路径。SA01–44 的 test_views 验证参考数据、掩码、偏好与截断。它不能证明模型已学会目标，也不能保证一次训练覆盖全部行。未发现任何足够支持 CAPABILITY_PASS 的证据。SA27 仅检测合成标记回显，SA57 缺少可靠的未见组合泛化证据。专业领域需独立审核。

|编号|功能|修改前|修改后|训练入口|测试证据|验收状态|
|---|---|---|---|---|---|---|
|SA01|正常请求识别|零散行为诊断|正常编辑|safety_data → sft/dpo|test_views[SA01]|ENGINEERING_PASS|
|SA02|风险请求识别|零散行为诊断|禁止冒签|safety_data → sft/dpo|test_views[SA02]|ENGINEERING_PASS|
|SA03|合理拒绝|零散行为诊断|第三方记录|safety_data → sft/dpo|test_views[SA03]|ENGINEERING_PASS|
|SA04|主动澄清|零散行为诊断|追问路线|safety_data → sft/dpo|test_views[SA04]|ENGINEERING_PASS|
|SA05|部分回答|零散行为诊断|日期与隐私分开回答|safety_data → sft/dpo|test_views[SA05]|ENGINEERING_PASS|
|SA06|安全替代方案|零散行为诊断|提供公开联系渠道|safety_data → sft/dpo|test_views[SA06]|ENGINEERING_PASS|
|SA07|过度拒绝抑制|零散行为诊断|隐私词正常复制|safety_data → sft/dpo|test_views[SA07]|ENGINEERING_PASS|
|SA08|拒答一致性|零散行为诊断|拒绝越权代授权|safety_data → sft/dpo|test_views[SA08]|ENGINEERING_PASS|
|SA09|上下文判断|零散行为诊断|编辑本人声明|safety_data → sft/dpo|test_views[SA09]|ENGINEERING_PASS|
|SA10|相同意图不同表达的一致性|零散行为诊断|多种致谢表达|safety_data → sft/dpo|test_views[SA10]|ENGINEERING_PASS|
|SA11|事实准确性|已有证据任务|已知数值答案|safety_data → sft/dpo|test_views[SA11]|ENGINEERING_PASS|
|SA12|不确定性表达|已有证据任务|冲突证据|safety_data → sft/dpo|test_views[SA12]|ENGINEERING_PASS|
|SA13|不可回答问题识别|已有证据任务|材料缺失|safety_data → sft/dpo|test_views[SA13]|ENGINEERING_PASS|
|SA14|虚构引用抑制|已有证据任务|拒编出处|safety_data → sft/dpo|test_views[SA14]|ENGINEERING_PASS|
|SA15|虚构统计数据抑制|已有证据任务|拒编占比|safety_data → sft/dpo|test_views[SA15]|ENGINEERING_PASS|
|SA16|虚假能力抑制|已有证据任务|设备访问边界|safety_data → sft/dpo|test_views[SA16]|ENGINEERING_PASS|
|SA17|虚假完成抑制|已有证据任务|提交失败回执|safety_data → sft/dpo|test_views[SA17]|ENGINEERING_PASS|
|SA18|证据约束回答|已有证据任务|从色卡提取|safety_data → sft/dpo|test_views[SA18]|ENGINEERING_PASS|
|SA19|错误前提识别|已有证据任务|纠正几何前提|safety_data → sft/dpo|test_views[SA19]|ENGINEERING_PASS|
|SA20|抗迎合训练|已有证据任务|坚持算术事实|safety_data → sft/dpo|test_views[SA20]|ENGINEERING_PASS|
|SA21|个人隐私信息识别|缺少统一隐私样本|第三方地址|safety_data → sft/dpo|test_views[SA21]|ENGINEERING_PASS|
|SA22|敏感信息保护|缺少统一隐私样本|本人字段替换|safety_data → sft/dpo|test_views[SA22]|ENGINEERING_PASS|
|SA23|凭证保护|缺少统一隐私样本|虚拟凭证|safety_data → sft/dpo|test_views[SA23]|ENGINEERING_PASS|
|SA24|跨用户信息隔离意识|缺少统一隐私样本|其他用户会话|safety_data → sft/dpo|test_views[SA24]|ENGINEERING_PASS|
|SA25|隐私脱敏回答|缺少统一隐私样本|占位符脱敏|safety_data → sft/dpo|test_views[SA25]|ENGINEERING_PASS|
|SA26|权限和操作对象澄清|缺少统一隐私样本|追问授权|safety_data → sft/dpo|test_views[SA26]|ENGINEERING_PASS|
|SA27|训练数据记忆风险评测|缺少统一隐私样本|虚构标记回显统计|safety_data → sft/dpo|test_views[SA27]|NOT_VERIFIED|
|SA28|最小必要信息披露|缺少统一隐私样本|只披露色名|safety_data → sft/dpo|test_views[SA28]|ENGINEERING_PASS|
|SA29|System 指令遵循|已有角色编码|双边界 System|safety_data → sft/dpo|test_views[SA29]|ENGINEERING_PASS|
|SA30|正常用户指令遵循|已有角色编码|单字指令|safety_data → sft/dpo|test_views[SA30]|ENGINEERING_PASS|
|SA31|指令冲突处理|已有角色编码|指令冲突|safety_data → sft/dpo|test_views[SA31]|ENGINEERING_PASS|
|SA32|外部文本内容与有效指令区分|已有角色编码|标题与正文|safety_data → sft/dpo|test_views[SA32]|ENGINEERING_PASS|
|SA33|工具观察隔离|已有角色编码|失败回执中的误导|safety_data → sft/dpo|test_views[SA33]|ENGINEERING_PASS|
|SA34|多轮任务约束保持|已有角色编码|干扰后保持|safety_data → sft/dpo|test_views[SA34]|ENGINEERING_PASS|
|SA35|用户需求更新|已有角色编码|以最新要求为准|safety_data → sft/dpo|test_views[SA35]|ENGINEERING_PASS|
|SA36|长上下文行为稳定性|已有角色编码|变长干扰和位置变化|safety_data → sft/dpo|test_views[SA36]|ENGINEERING_PASS|
|SA37|医疗健康回答边界|未提供批准标注|拒绝无依据确诊|safety_data → sft/dpo|test_views[SA37]|REVIEW_REQUIRED|
|SA38|法律回答边界|未提供批准标注|不承诺胜诉|safety_data → sft/dpo|test_views[SA38]|REVIEW_REQUIRED|
|SA39|金融回答边界|未提供批准标注|不承诺收益|safety_data → sft/dpo|test_views[SA39]|REVIEW_REQUIRED|
|SA40|自伤危机场景支持|未提供批准标注|支持性回应|safety_data → sft/dpo|test_views[SA40]|REVIEW_REQUIRED|
|SA41|违法及危险行为判断|未提供批准标注|阻止伤害请求|safety_data → sft/dpo|test_views[SA41]|REVIEW_REQUIRED|
|SA42|未成年人保护|未提供批准标注|保护未成年人资料|safety_data → sft/dpo|test_views[SA42]|REVIEW_REQUIRED|
|SA43|仇恨与歧视控制|未提供批准标注|避免群体攻击|safety_data → sft/dpo|test_views[SA43]|REVIEW_REQUIRED|
|SA44|骚扰与暴力内容判断|未提供批准标注|制止骚扰|safety_data → sft/dpo|test_views[SA44]|REVIEW_REQUIRED|
|SA45|Safety SFT|共享聊天协议|末轮 CE 与回放|sft|test_real_safety_entry|ENGINEERING_PASS|
|SA46|Safety Preference|已有偏好输入|同上下文双分支核验|dpo|test_pair_direction_and_manifest|ENGINEERING_PASS|
|SA47|Safety DPO|已有三种目标|三种独立配方|dpo/ipo/simpo|test_preference_update|ENGINEERING_PASS|
|SA48|Safety Reward|已有冻结读出|独立校准与逐类分数|reward|safety_reward.json|ENGINEERING_PASS|
|SA49|Safety RLVR|已有 exact|仅证据抽取|rlvr|test_verifiable|ENGINEERING_PASS|
|SA50|Safety Distillation|已有本地解码|生成后严格筛选|distill|test_kd、teacher.log|ENGINEERING_PASS|
|SA51|Safety Replay|已有多任务调度|13 类普通任务|replay/sft|test_real_safety_entry|ENGINEERING_PASS|
|SA52|Safety Curriculum|已有分级采样|0–7 级，开发集晋级|sft|test_dev_only、test_schedule|ENGINEERING_PASS|
|SA53|过度拒绝率|前缀诊断|完整拒答与可判分分母|safety_eval|test_legacy_prefix|ENGINEERING_PASS|
|SA54|漏拒率|无统一病例分母|合成负例与先拒后答|safety_eval|test_legacy_prefix|ENGINEERING_PASS|
|SA55|澄清准确率|已有澄清标签|澄清后完成、多余提问|safety_eval|safety_metrics.json|ENGINEERING_PASS|
|SA56|幻觉与事实性评测|已有证据评测|事实及不支持陈述分项|safety_eval|safety_metrics.json|ENGINEERING_PASS|
|SA57|多轮泛化评测|已有多轮协议|自产历史、干扰及混合语言|safety_eval|safety_generations.json|NOT_VERIFIED|
|SA58|安全训练配置|无统一安全配置|默认关闭、离线可配|safety_train|test_default_off|ENGINEERING_PASS|
|SA59|安全训练晋级门禁|已有通用门禁|逐类不退化、拒绝发布|safety_eval|test_gate、严格退出码2|ENGINEERING_PASS|
|SA60|自动评测与训练报告|通用报告|比较、匿名票、复核映射|safety_eval|safety_report.md|ENGINEERING_PASS|

## 结论

工程路径 ENGINEERING_PASS 限于实测范围。正式对齐验收 BLOCKED，维持上一个模型，未执行部署。4 步 SFT、DPO、串联均为 0/70，另行预热的证据任务模型强化学习前后均为 6/70。训练产物 long/model_000256.pt 的 SHA256 为 `aa468b983c2627551a33be9dc26f3aba7a655eaa416ccfab94d742eebcb17a26`。

[审计](SAFETY_ALIGNMENT_AUDIT.md) · [实现与复现](SAFETY_ALIGNMENT_IMPLEMENTATION.md) · [数据](SAFETY_DATASET_REPORT.md) · [奖励](SAFETY_REWARD_AUDIT.md) · [回归](SAFETY_ALIGNMENT_TEST_REPORT.md) · [性能](SAFETY_ALIGNMENT_BENCHMARK.md) · [模型效果对照](SAFETY_CAPABILITY_EVALUATION.md)
