# 精度测试状态

核心审计修复使用 WSL、PyTorch 2.9.1+cu128 和 RTX 4060 Ti 验证了 FP8 前向与反向、共享权重与优化器恢复、推理驻留权重，以及 64M Dense 注意力后端的短程 CUDA 更新。跨设备复现、长程训练质量以及其余 Attention、MTP、MoE 组合需要分别登记。64M 对照条件和复现命令见 [MiniMind 对照训练](minimind_comparison.md)。

合成 6400 词表验收中，`minimind3` 先完成 16 步 FP8 BASE，再完成 16 步 BF16 SFT。BASE 转换了 56 个 Linear，两阶段均从第 1 步恢复并与连续训练的权重、优化器状态和批次序列逐位一致。BASE 终态验证中断后恢复时新增更新数为 0。SFT checkpoint 可加载并执行工具对话，合成训练模型在两个工具任务上都未达到成功条件。

```sh
python -m scripts.prepare_minimind_smoke artifacts/minimind-fixture
python -m scripts.verify_minimind_64m artifacts/minimind-fixture artifacts/minimind3-check \
  --device cuda --architecture minimind3 --fp8
```

具备依赖和目标 GPU 后，至少运行：

```sh
python -m pytest -q tests/test_precision_policy.py tests/test_precision_report.py tests/test_model_config.py tests/test_checkpoint_manager.py tests/test_training_stability.py tests/test_attention_fallback.py tests/test_moe_grouped.py tests/test_fp8_alignment.py
python -m scripts.bench_precision_training --out /results/precision_benchmark.json
```

还需分别在目标 GPU 上执行 P01–P04，检查 `precision_report`、恢复训练、FP8 数值误差和性能。测试记录应区分 `PASS`、`FAIL`、`NOT RUN`。
