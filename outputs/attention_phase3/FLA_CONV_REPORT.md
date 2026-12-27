# FLA_CONV_REPORT

原有 FP32 预激活补丁保留。历史 FLA 0.6.2 隔离卷积测试为 384 组通过，单独补丁的历史整模型为 958/5,574 个超差。本阶段未重跑真实训练、Graph 或恢复。[历史专项](../attention_numerical_followup_c025327/FINAL_REPORT.md)

基线 `9ef7df77db23856f10c87d9017ba88307e6391b1`。WSL、RTX 4060 Ti、PyTorch 2.9.1+cu128、CUDA 12.8、FA2 2.8.3、FLA 0.6.2。本阶段只新增分阶段诊断脚本及报告，复用了既有本地复跑脚本。使用原 `atol=0.001, rtol=0.05` 作算子梯度比较。未执行的项目没有本阶段误差或测试日志。

执行命令（WSL，原 FA2 环境）

```bash
python -m scripts.audit_fa2_dq_determinism --output outputs/attention_phase3/fa2-repeat
python -m scripts.audit_fa2_precision_stages outputs/attention_phase3/fa2-repeat outputs/attention_phase3/fa2-stages.json
```

[重复运行 JSON](fa2-repeat/summary.json) · [分阶段原始 JSON](fa2-stages.json)
