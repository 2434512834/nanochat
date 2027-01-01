# 参与 Nanochat 开发

在 Linux 或 WSL 的仓库根目录执行下列命令。`uv.lock` 随依赖变更一起提交。

```bash
uv sync --locked --extra cpu --extra hf --group dev
source .venv/bin/activate
ruff check nanochat scripts data eval advanced_llm tests experiments tasks rsi
ruff format --check nanochat/__main__.py nanochat/data_profile.py scripts/run_training.py
python -m pytest tests/test_data_profile.py tests/test_training_config.py
python -m nanochat smoke --device-type cpu --mode smoke
```

修复训练、推理或数据问题时，请提供最小复现、预期行为、依赖版本与测试命令。GPU 相关变更同时记录显卡、驱动、后端、精度和上下文长度。涉及数值误差时，使用同一输入、随机种子和计算精度，并保留有独立验证价值的断言。

训练配方放在 `configs/`，语料样例放在 `data/`，评估输入放在 `eval/fixtures/`，实验输出放在 `outputs/`。提交前确认数据、模型和第三方代码的来源与许可。性能结论须附硬件、参数、测量方法和可复现命令。
