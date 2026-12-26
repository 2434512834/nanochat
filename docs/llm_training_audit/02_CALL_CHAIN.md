# 入口和实际依赖

对 main 61bdeefd 的工作树执行路径跟踪。Git 跟踪文件 1666 个。nanochat 192、scripts 194、runs 65、configs 18、data 99、eval 54、tasks 7、tests 241、experiments 109、advanced_llm 21、research 444、docs 167。按主入口、损失与更新、状态、数据和测试关联检查。实验和研究目录按引用抽查，未逐行核完所有分支。研究代码或兼容包装不能证明正式启用。

```mermaid
flowchart TD
 W["ampere.sh a100 或 a800 · 3090.sh · 4060_full.sh"] --> L[launch_text]
 L --> P["formal_plan + formal_cycle.json + joint schedule"]
 P --> B["计算预算 / 冻结计划 / 数据视图 / 隔离审计"]
 B --> V["stage_pipeline V2 → training_cycle.run_cycle"]
 V --> T["tok_train → base_train → indexer_train"]
 T --> M["mid_train.compile_plan → 7 × cpt_train"]
 M --> S["chat_sft → cold_start"]
 S --> K{启用教师}
 K -->|是| D[distill_train]
 K -->|否| J[联合 RLVR]
 D --> J
 J --> A[agent_train]
 A --> O["可选 DPO / 自我改进"]
 V --> H["按配置拟合 reward_train → 验证头及来源"]
 H --> J
 V --> N["原子 stage_pipeline → stage_train"]
 N --> U["独立数据守卫 → 编码 → 采样 → GPT → 目标归约 → backward → StageGroup → optimizer"]
 U --> C["提交 checkpoint 和指标 → gate → 晋级或停止"]
 C --> F["training_candidates → strict_run 开发集选择 → 锁定一个 ID → 最终保留集"]
 F --> I["build_model + 绑定 tokenizer → Engine / generate"]
```

图示为依赖关系。实际顺序取解析后的 stages，MID 在 SFT 前展开。A100.sh、A800.sh 未见，大小写敏感系统请用 ampere.sh。3090 和 4060 是实验路径。scripts/chat_rl.py 是另一套 RL 入口，未串入联合配方。scripts/cold_start、distill_train、chat_dpo、agent_train 是不同约束的包装，执行时复用 stage_train。BASE、SFT、Indexer 有独立循环，不能套用 stage_train 的全部选项。

|检查位置|实际控制与风险|
|---|---|
|launch_text.build_plan / formal_plan|设备档案、教师、批量和参数覆盖，新增互斥预算及 dry-run。只看 JSON 原文会漏掉展开参数|
|prepare_formal_data / text_inventory / training_routes.admission|分片、输入摘要、隔离与 prompt 身份。原始来源、近义改写仍需独立治理|
|base_train / dataloader / gpt / optim|分片打包，按有效标签归约，调度学习率，检查梯度，更新后推进计数。含预取，读取偏移不能直接作已训练偏移|
|chat_sft / tokenizer / chat_protocol|对话渲染、监督区间、隔离位置及结束标志。跨阶段加载模型和词表，阶段内恢复优化器与采样状态|
|stage_train / training_routes|CPT 预测移位文本或 FIM，蒸馏用回复或教师分布，偏好用成对回复，策略只对动作计分。各目标分母不同|
|training_cycle / promotion|最新提交不一定完成最终评估。检查来源、门槛和 checkpoint_id 后才传给下一阶段。拒绝时保留父版本，不能把跳过当通过|
|strict / strict_run / checkpoint_manager|候选按开发集，固定单版本后取保留集。词表、权重和配置绑定，不能用目录名替代身份或把 best.json 作最终成绩|

[实跑范围](../../实验报告/专项测试/20_REGRESSION_RESULTS.md) 含从新词表到 DPO 的独立 CPU 配方。真实联合策略的成功传播、正式数据准备、跨机和生产服务仍未闭环。
