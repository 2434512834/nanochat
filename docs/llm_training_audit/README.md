# 纯文字训练体系审计

**正式训练 BLOCKED。** [先看结论](01_SUMMARY.md) · [执行和失败明细](../../实验报告/专项测试/20_REGRESSION_RESULTS.md) · [验收与 19 问](23_FINAL_ACCEPTANCE.md) · [机器可读摘要](summary.json)

新建正式训练需要显式 MID 预算。先读 [预算语义](08_TRAINING_BUDGET.md)，再用 [配置示例](22_IMPLEMENTATION_ROADMAP.md) 预览。[七段示例](../../runs/mid_coverage.example.json) 和 [阶段预算示例](../../runs/stage_budgets.example.json) 只用于解释单位和准入条件。

|序号|报告|
|---|---|
|0|[修改前基线](00_BASELINE.md)|
|1|[审计摘要](01_SUMMARY.md)|
|2|[调用链与依赖](02_CALL_CHAIN.md)|
|3|[78 项生命周期矩阵](03_LIFECYCLE.md)|
|4|[论文与工程对照](04_GAP_ANALYSIS.md)|
|5|[缺陷与九类风险](05_BUG_AUDIT.md)|
|6|[冗余计算](06_REDUNDANT_COMPUTATION.md)|
|7|[架构与数学](07_ARCHITECTURE.md)|
|8|[预算与覆盖率](08_TRAINING_BUDGET.md)|
|9|[预训练健康](09_PRETRAINING.md)|
|10|[七阶段中期训练](10_MID_TRAINING.md)|
|11|[监督微调](11_SFT.md)|
|12|[推理与修订](12_REASONING.md)|
|13|[奖励模型](13_REWARD_MODEL.md)|
|14|[偏好与强化学习](14_REINFORCEMENT_LEARNING.md)|
|15|[对齐与人工复核](15_ALIGNMENT.md)|
|16|[长上下文](16_LONG_CONTEXT.md)|
|17|[阶段晋级与独立评测](17_EVALUATION.md)|
|18|[扩展与分布式](18_SCALABILITY.md)|
|19|[检查点与恢复](19_CHECKPOINT_RESUME.md)|
|20|[测试明细与复制对照](../../实验报告/专项测试/20_REGRESSION_RESULTS.md)|
|21|[性能与显存](../../实验报告/专项测试/21_PERFORMANCE.md)|
|22|[12 个配置示例及复现命令](22_IMPLEMENTATION_ROADMAP.md)|
|23|[验收表与 19 问](23_FINAL_ACCEPTANCE.md)|

summary.json 包含 78 行、问题编号、分批成绩和本次验证的源码清单。摘要按文件路径排序，以 sha256sum 格式和 LF 结尾生成，记录验证时的实际字节。Git 在不同系统自动转换换行符后字节摘要可能不同。历史数字和本次配对结果分别标注。
