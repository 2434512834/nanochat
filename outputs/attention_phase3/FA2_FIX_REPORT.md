# FA2_FIX_REPORT

显式 FP32 VJP 使用相同 BF16 输入和 dO，重算 Softmax 及减项，最后写回 BF16。三种布局对 Math 的 dQ/dK/dV 均零超差，最大绝差 0.00390625。它使用全注意力矩阵，仅供诊断。现有 FA2 内核用相同输入仍失败。尚未找到保持分块内存复杂度、兼容现有接口且通过原门禁的最小修复，因此未接入训练。历史确定性整模型仍为 334/2,103。

基线 `9ef7df77db23856f10c87d9017ba88307e6391b1`。WSL、RTX 4060 Ti、PyTorch 2.9.1+cu128、CUDA 12.8、FA2 2.8.3、FLA 0.6.2。本阶段只新增分阶段诊断脚本及报告，复用了既有本地复跑脚本。使用原 `atol=0.001, rtol=0.05` 作算子梯度比较。未执行的项目没有本阶段误差或测试日志。

执行命令（WSL，原 FA2 环境）

```bash
python -m scripts.audit_fa2_dq_determinism --output outputs/attention_phase3/fa2-repeat
python -m scripts.audit_fa2_precision_stages outputs/attention_phase3/fa2-repeat outputs/attention_phase3/fa2-stages.json
```

[重复运行 JSON](fa2-repeat/summary.json) · [分阶段原始 JSON](fa2-stages.json)
