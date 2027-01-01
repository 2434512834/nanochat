# 参与 Nanochat 开发

在 Linux 或 WSL 的仓库根目录执行下列命令。`uv.lock` 随依赖变更一起提交。

```bash
uv sync --locked --extra cpu --extra hf --group dev
source .venv/bin/activate
ruff check nanochat scripts data eval advanced_llm tests experiments tasks rsi
ruff format --check nanochat/__main__.py nanochat/data_profile.py scripts/run_training.py
python -m nanochat --help
for launcher in runs/*.sh; do bash -n "$launcher" || exit 1; done
python -m pytest -q tests/test_training_entrypoints.py tests/test_checkpoint_execution.py
python -m nanochat smoke --device-type cpu --mode smoke
```

完整测试使用 `python -m pytest -q`。要复现 [CPU CI](.github/workflows/ci.yml) 的离线设置，先执行以下命令。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 WANDB_MODE=disabled
export NANOCHAT_OFFLINE=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
```

在另一个终端验证 CUDA，避免继承 CPU 的设备屏蔽设置。

```bash
uv sync --locked --extra gpu --group dev
source .venv/bin/activate
python -m nanochat train gpu auto check
python -m pytest -q tests/test_gpu_integration_regressions.py tests/test_kv_cache_gpt.py
python -m nanochat smoke --device-type cuda --mode smoke
```

## 修改约定

- 训练入口通过 `main()` 启动。导入模块时避免解析参数、初始化进程组或写入模型。新增一级命令需更新 [命令注册表](nanochat/__main__.py)。
- 共享训练逻辑放在 `nanochat/training/`。变更恢复逻辑时，同时验证新训练、中断重启、旧格式读取及不兼容数据被拒绝的情况。
- 用 `git diff -w` 可聚焦训练入口的逻辑变化。执行验收时保持源码稳定，训练记录会检查归档期间文件是否被修改。

修复训练、推理或数据问题时，请提供最小复现、预期行为、依赖版本与测试命令。GPU 相关变更同时记录显卡、驱动、后端、精度和上下文长度。涉及数值误差时，使用同一输入、随机种子和计算精度，并保留有独立验证价值的断言。

训练配方放在 `configs/`，语料样例放在 `data/`，评估输入放在 `eval/fixtures/`，实验输出放在 `outputs/`。提交前确认数据、模型和第三方代码的来源与许可。性能结论须附硬件、参数、测量方法和可复现命令。
