# 文件删除清单

基线为本地 `main@da6e4de`。本次只删除以下两个 Git 跟踪的零字节文件。两者从提交 `5484293` 引入，历史中未装入实现。

| 文件 | 删除依据 | 风险与核验 |
|---|---|---|
| `data/data_auditor/rules/single/__init__.py` | 目录没有规则实现。单条规则由 `common/text.py` 和 `code.py` 提供，注册表直接引用它们。 | 删除后验证显式注册、可选规则及代码读取。仅依赖该空包名的仓库外导入可能受影响。 |
| `data/data_auditor/rules/multi/__init__.py` | 目录没有子模块。数据集规则在 `dataset.py`，由 `registry.py` 直接导入。 | 验证跨记录及数据集检查。未发现插件枚举这两个目录。 |

`data.data_auditor.audit` 和直接脚本入口均经 `rules.registry.rules_for_source` 选规则。历史索引和审计哈希中保留了旧路径。扫描 Python、Shell、Notebook、配置及文档未发现运行入口使用上述包。空文件可按基线同路径恢复，删除记录也在独立补丁中。

## 保留项目

- 3 个零字节包标记为 `nanochat/__init__.py`、`nanochat/reasoning/__init__.py`、`data/data_auditor/rules/common/__init__.py`。这些目录内有实际模块或相对导入。
- 9 个只有模块说明的包为 `data`、`data/data_auditor`、其下的 `auditor` 和 `data_reader`、`data/parquet`、`nanochat/agent`、`nanochat/gpu_profiles`、`nanochat/training_routes` 和 `rsi`。保留包边界和用途说明。
- 项目范围内无仅含注释的 Python 文件，扫描时未找到需要删除的独立空目录。旧目录内 Git 忽略的本地字节码留在原位。
- 未清除输出、缓存、数据、模型、优化器状态、日志、压缩档案、历史报告、Notebook、实验资源或测试文件。
