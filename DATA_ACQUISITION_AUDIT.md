# Phase-01 数据采集审计（进行中）

## 修改前基线（2026-12-26）

- Git HEAD：`969605f505095606950f5ed4fa35be52d92606be`。
- 工作区已有大量未提交修改与删除；本次不清理、不覆盖这些变更。`tasks/common.py`、`nanochat/offline.py` 和 `tests/test_offline_preflight.py` 均已有用户修改。
- WSL 项目虚拟环境执行 ` .venv/bin/python -m pytest tests/test_fetch_training_corpora.py data/tests/test_data_cli.py data/tests/test_data_reader.py -q`：33 passed，1 skipped。
- 入口：`scripts/fetch_training_corpora.py` 采集固定 ModelScope 文件；`data/cli.py` 负责数据检查与转换；`tasks/common.py::load_hub_dataset` 在任务加载时按需下载 Hugging Face Parquet。
- 调用链：任务入口 → `load_hub_dataset` → Hub 分片清单 → 临时文件下载 → 原子替换 → `manifest.json` → 缓存读取 → PyArrow。离线预检经 `nanochat/offline.py::_task_cache_issues` 检查缓存。

## 已确认问题、影响和计划

P1：任务缓存 Manifest 只含文件名。已发布缓存文件被改写后，文件存在性检查仍可通过，读取可能产生静默错误。影响任务训练与评测数据；与历史数据完整性和恢复、静默错误风险相关。计划为新缓存记录分片大小和 SHA256，并在读取与离线预检时核验。保留旧版 Manifest 的读取兼容性，但其文件内容无可信校验依据，需重新采集才能升级。风险为新增哈希 I/O 开销及兼容旧缓存的识别逻辑。

验收：定向测试应覆盖新下载 Manifest、缓存修改、离线预检、旧缓存读取；再执行相关数据测试。性能变化须实测，不能推测。

## 其余功能状态

用户请求的 A01–A26 跨越现有固定清单采集、任务按需下载、数据格式读取和数据质量审计多个路径。当前仅确认上述局部调用链；其余项目尚未完成逐项动态验收，不标记为通过。真实公网、故障注入全矩阵、5 次独立 A/B 基准和下游训练兼容性均未验证。
