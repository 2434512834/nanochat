# 数据清洗测试报告

环境：WSL Linux，项目 `.venv/bin/python`。本次修改仅涉及 CPU 清洗入口，未使用 GPU。

| 阶段 | 命令 | 结果 |
|---|---|---|
| 修改前基线 | `.venv/bin/python -m pytest data/tests/test_quality_provenance.py tests/test_training_quality_ops.py tests/test_session_quality.py -q` | 54 passed |
| 定向测试 | `.venv/bin/python -m pytest data/tests/test_clean_cli.py data/tests/test_data_cli.py tests/test_training_quality_ops.py -q` | 30 passed |
| 扩展回归 | `.venv/bin/python -m pytest data/tests data/data_auditor/tests tests/test_training_quality_ops.py tests/test_session_quality.py tests/test_clean_dialogues.py tests/test_check_clean_dialogues.py -q --disable-warnings --maxfail=1` | 561 passed，1 skipped |
| 真实入口 | `.venv/bin/python -m data.cli clean --config configs/data/clean.example.yaml --profile base --dry-run` | 退出码 0，状态 READY |
| 真实发布 | `.venv/bin/python -m data.cli clean --config configs/data/clean.example.yaml --profile base --output-dir /tmp/nanochat-clean-<unique>` | 退出码 0，状态 READY；生成 accepted、quarantine、findings、manifest |

新增测试覆盖 YAML 配置、profile、训练与验证分区、重复样本隔离、原始文件 SHA256 不变、已有目录拒绝覆盖、dry-run、未知 profile 与重复 YAML key。未执行多进程、异常退出恢复、1 万至 100 万条基准、语义标注集 Precision/Recall/F1、训练阶段全矩阵兼容测试。

历史 Bug 检查：数据完整性、分区隔离、静默错误、Manifest 发布由定向与扩展回归覆盖；训练数值、CUDA Stream、Checkpoint、KV Cache 不在本次修改调用链，专项测试未执行。新增 CLI 没有改变训练算法或模型结构。
