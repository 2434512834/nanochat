# FLA_NORMALIZATION_REPORT

本阶段未进入 FLA 候选修改。历史独立对照发现 Scan 使用范数下限，FLA 使用平方和内加 epsilon。保留 FP32 保存量能消除 21 个 BF16 探针中的已观测梯度超差，统一数学契约尚未验收。[历史算子证据](../../docs/fa2-fla-operator-audit.md)

基线 `9ef7df77db23856f10c87d9017ba88307e6391b1`。WSL、RTX 4060 Ti、PyTorch 2.9.1+cu128、CUDA 12.8、FA2 2.8.3、FLA 0.6.2。本阶段只新增分阶段诊断脚本及报告，复用了既有本地复跑脚本。使用原 `atol=0.001, rtol=0.05` 作算子梯度比较。未执行的项目没有本阶段误差或测试日志。

执行命令（WSL，原 FA2 环境）

```bash
python -m scripts.audit_fa2_dq_determinism --output outputs/attention_phase3/fa2-repeat
python -m scripts.audit_fa2_precision_stages outputs/attention_phase3/fa2-repeat outputs/attention_phase3/fa2-stages.json
```

[重复运行 JSON](fa2-repeat/summary.json) · [分阶段原始 JSON](fa2-stages.json)
