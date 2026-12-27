# FLA_COMBINATION_MATRIX

本阶段八组均未执行。历史结果独立列出，仅用于保留证据。

| 归一化 | 卷积 | KDA | 历史整模型超差 Embedding/LM Head |
| --- | --- | --- | --- |
| 原 | 原 | 原 | 970/5,574 |
| 候选 | 原 | 原 | 980/5,540，历史候选保留 FLA 公式 |
| 原 | 候选 | 原 | 958/5,574 |
| 原 | 原 | 候选 | 未取得与完整矩阵同口径的结果 |
| 候选 | 候选 | 原 | 未验证 |
| 候选 | 原 | 候选 | 未验证 |
| 原 | 候选 | 候选 | 937/3,951 |
| 候选 | 候选 | 候选 | 未验证 |

[历史原版与卷积](../../docs/fa2-fla-bug-fix-report.md) · [历史组合 JSON](../attention_gate_root_cause/kda-overlay-ieee.json)

基线 `9ef7df77db23856f10c87d9017ba88307e6391b1`。WSL、RTX 4060 Ti、PyTorch 2.9.1+cu128、CUDA 12.8、FA2 2.8.3、FLA 0.6.2。本阶段只新增分阶段诊断脚本及报告，复用了既有本地复跑脚本。使用原 `atol=0.001, rtol=0.05` 作算子梯度比较。未执行的项目没有本阶段误差或测试日志。

执行命令（WSL，原 FA2 环境）

```bash
python -m scripts.audit_fa2_dq_determinism --output outputs/attention_phase3/fa2-repeat
python -m scripts.audit_fa2_precision_stages outputs/attention_phase3/fa2-repeat outputs/attention_phase3/fa2-stages.json
```

[重复运行 JSON](fa2-repeat/summary.json) · [分阶段原始 JSON](fa2-stages.json)
