# 纯文本训练体系审计

本次以本地 `main` 和 `origin/main` 的 `a09a2ce` 为比对基线，实施工作区为 `15d6e4b` 加现有未提交改动。检查范围聚焦现有纯文本、单卡入口。多模态、多 GPU 和 Agent 不纳入。

本批确认一项 SFT 数据契约缺陷。配置校验只保证每个权重是正有限数。多个有限数相加可能溢出，累计边界也可能因浮点舍入重合。原采样器会在这些输入下产生不可用的分布，包括来源消失或索引越界。修复在权重解析、有效 Token 估算及采样分布构造时校验相关数值。对于合法分布，保留随机种子、临界值比较和 Loss 归一化规则。

现有实现中，BASE 的 [BPB 评测](audits/base_generalization_evidence.md)已经绑定 train/val 实际切片；[数据目录](../nanochat/data_quality/data_catalog.py)承担身份与污染治理；[多阶段编排](pipeline/PIPELINE_OPERATIONS.md)已覆盖本地运行与恢复。把这些组件纳入实验比再建一套入口更容易形成可复现的证据。
