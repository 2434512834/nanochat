# 数据采集测试报告

环境：WSL Linux，仓库 `.venv/bin/python`。本次未执行 GPU 测试；修改仅涉及 CPU 数据缓存路径。

| 阶段 | 命令 | 结果 |
|---|---|---|
| 修改前基线 | `.venv/bin/python -m pytest tests/test_fetch_training_corpora.py data/tests/test_data_cli.py data/tests/test_data_reader.py -q` | 33 passed，1 skipped |
| 定向回归 | `.venv/bin/python -m pytest tests/test_offline_preflight.py tests/test_fetch_training_corpora.py data/tests/test_data_cli.py data/tests/test_data_reader.py -q` | 55 passed，1 skipped |
| 扩展回归 | `.venv/bin/python -m pytest data/tests tests/test_offline_preflight.py tests/test_sft_recipe_resume.py tests/test_audit_repairs.py -q --disable-warnings --maxfail=1` | 396 passed，2 skipped |

新增测试覆盖：在线下载 Manifest 的分片大小与 SHA256、合法 Parquet 文件被替换后的读取拒绝、离线预检报错。原有测试覆盖旧缓存读取、Manifest 身份检查和缓存缺失。未执行真实公网测试、完整故障注入矩阵、下游训练冒烟测试与性能 A/B。

历史 Bug 对照：数据完整性和静默错误相关，已执行上述定向测试；Checkpoint 恢复、CUDA Stream、梯度、KV Cache、训练性能与本次代码修改无直接关系，未执行专项测试。最终状态为局部通过，Phase-01 总体验收仍未完成。
