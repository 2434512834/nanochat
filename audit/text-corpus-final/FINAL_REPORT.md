# LCCC-base 全量只读审计

逐行解压 /hy-tmp/nanochat-branch-review/corpus/ 下三份 gzip，以完整原始消息数组 SHA256 在磁盘 SQLite 上去重。扫描前后源文件 SHA256 全部相同。解析未报错，未发现空白消息。结构有效仅指非空字符串数组。奇数消息在 LCCC 交替角色语义下意味着末条用户消息未配对。

| split | 行数 | 精确唯一 | 分区内重复多出行数 | 2 条消息 | 至少 4 条消息 | 奇数消息 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 6820506 | 6819450 | 1056 | 3354232 | 1538914 | 2334446 |
| valid | 20000 | 19996 | 4 | 11508 | 3861 | 5801 |
| test | 10000 | 10000 | 0 | 5421 | 2097 | 3122 |

总计 6,850,506 条。3 个唯一完整对话跨 valid/test，精确检测未发现 train 与两个评测 split 的完整对话交集。监督前缀、规范化重复、近似或语义泄漏尚未检查。

- PASS 全量读取、基础结构计数、源文件 SHA 对账与完整对话精确去重统计。
- FAIL valid/test 的精确隔离；LCCC 采样输入失败后同路径重试。
- BLOCKED 远端缺少 dev，未修复代码或执行正式 dry-run/apply。许可证、隐私、跨阶段泄漏和完整训练准入待验收。

云端 /hy-tmp/nanochat-branch-review/round10-text-audit/ 保留 source_inventory.json、corpus_profile.json、exact.sqlite、run.log。见 [代码审计与修复建议](../text-corpus-code-audit.md)。
