# 精度测试状态

核心审计修复使用 WSL、PyTorch 2.9.1+cu128 和 RTX 4060 Ti 验证了 FP8 前向与反向、共享权重与优化器恢复、推理驻留权重，以及 64M Dense 注意力后端的短程 CUDA 更新。跨设备复现、长程训练质量以及其余 Attention、MTP、MoE 组合需要分别登记。64M 对照条件和复现命令见 [MiniMind 对照训练](minimind_comparison.md)。

具备依赖和目标 GPU 后，至少运行：

```sh
python -m pytest -q tests/test_precision_policy.py tests/test_precision_report.py tests/test_model_config.py tests/test_checkpoint_manager.py tests/test_training_stability.py tests/test_attention_fallback.py tests/test_moe_grouped.py tests/test_fp8_alignment.py
python -m scripts.bench_precision_training --out /results/precision_benchmark.json
```

还需分别在目标 GPU 上执行 P01–P04，检查 `precision_report`、恢复训练、FP8 数值误差和性能。测试记录应区分 `PASS`、`FAIL`、`NOT RUN`。
