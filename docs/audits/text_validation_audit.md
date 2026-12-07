# 文本规范化与安全规则统一审计

以本地 `main` 工作区为准，沿 BASE 画像、模拟、正式对话清洗及 Parquet 转换核对调用关系。`text_cleaning.py` 已经负责 NFC、换行、布局与保留字符串转义。`unicode_controls.py` 的硬性规则和安全扫描器也已有公共实现。主要缺口是语言证据和安全判定在各入口中拼装，画像及正式清洗依赖不同的文本范围。

| 入口 | 本次接入 | 兼容性 |
| --- | --- | --- |
| `profile_base_dialogue` 和画像子模块 | 复用公共语言区域、OpenCC 方向证据和安全标签，报告记录规则版本 | 画像只读，不因命中改变语料。原始统计口径保留。 |
| `dialogue_profile_simulation` | 复用 `clean_messages` 的正式准入路径，同时保留画像用的重叠命中 | 保留首次拒绝及原有计数字段。实验策略仍可与正式报告比较。 |
| `prepare_base_dialogue` | 删除本地安全和语言判定，调用 `validate_and_normalize_text` | 默认多语言，显式 `zh_only` 时才启用中文门禁。保留角色、轮次、去重、切分和语义审核。代码和数学片段从语言判断排除。 |
| `prepare_pretrain_data` | 显式 `--text-policy multilingual` 或 `--text-policy chinese` 接入公共检查，并记录规则版本及策略 SHA256 | 默认保真转换、既有 `--clean-text` 和 catalog 绑定路径保持原有输入契约。显式策略只用于非 catalog 的清洗转换，阻断时终止发布，错误中只报告规则名。 |

`--text-policy-config` 也接受 `{"policy":"multilingual"}` 或 `{"policy":"chinese"}`。两种显式预训练策略均阻断扫描器定义的高风险和个人信息类别。`chinese` 额外按旧中文门禁处理繁体证据、假名和无汉字纯韩文，不强制每篇含汉字。OpenCC 结果作为 Han 文本的证据，包含假名或韩文的区域不被直接标成繁体中文。

JSONL、Parquet 和 Excel 的现有数据字段保持可用。显式策略增加可验证的可选 Manifest 字段，旧 Manifest 仍被新校验器接受。已经冻结的 catalog 继续引用其原规范化和归属记录，通过重新构建 catalog 才能改变该批次的准入策略。

## 回归与云端状态

Windows 回归发现路径 `stat` 与打开句柄 `fstat` 的文件标识不能直接比较。转换器在 Windows 改为从原生句柄读取统一的文件标识、大小和变更时间，并在读前、读后重新核对。源路径被替换及同大小改写的 SHA256 回归继续验证。POSIX 使用原有路径与句柄比较。

本地运行 `tests/data/test_text_validation.py`、`test_text_cleaning.py`、`test_prepare_base_dialogue.py`、`test_profile_base_dialogue.py` 和 `test_pretrain_source_hash.py`，共 95 项通过，耗时 22.61 秒。覆盖非法 Unicode、代码数学布局、多语言准入、共同的隐私阻断原因、策略 Manifest 校验、原有画像与转换回归。

云端未执行。对原 RTX 3090 实例重试多次，SSH 在握手阶段被拒绝或超时，未进入密码认证，补丁未上传。
