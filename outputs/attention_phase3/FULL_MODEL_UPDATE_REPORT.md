# FULL_MODEL_UPDATE_REPORT

前置生产兼容算子修复未通过。本阶段未执行整模型门禁。历史原版 FA2 为 332/2,103，FLA 为 970/5,574，隔离双补丁 FLA 为 937/3,951。[历史逐门禁 JSON](../attention_gate_root_cause/)

基线 `9ef7df77db23856f10c87d9017ba88307e6391b1`。WSL、RTX 4060 Ti、PyTorch 2.9.1+cu128、CUDA 12.8、FA2 2.8.3、FLA 0.6.2。本阶段只新增分阶段诊断脚本及报告，复用了既有本地复跑脚本。使用原 `atol=0.001, rtol=0.05` 作算子梯度比较。未执行的项目没有本阶段误差或测试日志。

执行命令（WSL，原 FA2 环境）

```bash
python -m scripts.audit_fa2_dq_determinism --output outputs/attention_phase3/fa2-repeat
python -m scripts.audit_fa2_precision_stages outputs/attention_phase3/fa2-repeat outputs/attention_phase3/fa2-stages.json
```

[重复运行 JSON](fa2-repeat/summary.json) · [分阶段原始 JSON](fa2-stages.json)
