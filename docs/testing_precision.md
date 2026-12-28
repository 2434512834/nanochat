# 精度测试状态

当前工作区没有可导入的 PyTorch 和 pytest。GPU 训练、FP8 GEMM、RTX 4060 性能、Attention/MTP/MoE 和 checkpoint 端到端测试均为 **NOT RUN**。不要把静态语法检查、模型名推断或计划生成视为 GPU 通过。

具备依赖和目标 GPU 后，至少运行：

```sh
python -m pytest -q tests/test_precision_policy.py tests/test_precision_report.py tests/test_model_config.py tests/test_checkpoint_manager.py tests/test_training_stability.py tests/test_attention_fallback.py tests/test_moe_grouped.py tests/test_fp8_alignment.py
python -m scripts.bench_precision_training --out /results/precision_benchmark.json
```

还需分别在目标 GPU 上执行 P01–P04，检查 `precision_report`、恢复训练、FP8 数值误差和性能。测试记录应区分 `PASS`、`FAIL`、`NOT RUN`。
