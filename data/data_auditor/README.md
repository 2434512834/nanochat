# 文本审计

读取一个或多个语料来源，将记录映射为统一的样本结构。默认执行空白文本和 Unicode 完整性检查。读取和字段映射保留原始文本。

## 在 WSL 中运行

从仓库根目录运行。先在 [sources.yaml](sources.yaml) 中填写语料路径，再启用数据源。示例来源默认停用。

~~~bash
cd /mnt/d/Python/nanochat
uv run --no-project --with-requirements data/data_auditor/requirements.txt \
  python -m data.data_auditor.audit
~~~

也可以直接运行同一个入口文件，或用以下参数覆盖配置和输出位置。

~~~bash
uv run --no-project --with-requirements data/data_auditor/requirements.txt \
  python data/data_auditor/audit.py --config /path/to/sources.yaml \
  --output-dir /path/to/audit-outputs --batch-size 1024
~~~

退出码 | 含义
--- | ---
`0` | 已输出报告，处理过程没有记录或数据源错误。
`1` | 已输出报告，存在数据源、记录或规则执行错误。结束信息显示错误数量。
`2` | 配置整体无效、输出与输入冲突，或报告发布失败。请查看终端错误。

## 配置来源

每个来源需要唯一的 `source_id`，启用的来源还要填写 `path` 和 `format`。配置使用 UTF-8。相对数据路径从仓库的 `data/` 目录解析。目录来源会递归读取对应扩展名的文件。

| 格式 | 读取选项 |
| --- | --- |
| `json` | 默认识别顶层对象或数组。可通过 `json_layout` 指定 `object` 或 `array`，通过 `records_path` 指定嵌套数组，如 `data.records`。字段名包含点时可用键列表。 |
| `jsonl` | 按行读取并保留行号。损坏行进入结果明细，后续行继续处理。 |
| `txt` | `text_mode` 支持 `line`、`file` 和 `separator`。分隔模式需填写 `separator`，分隔符保留在前一条记录末尾。 |
| `csv` | 可设置 `delimiter`、`quotechar`、`column_names` 和 `has_header`。无表头时需提供列名。 |
| `parquet` | 使用 `columns` 投影所需列，可设置来源的 `batch_size`。 |
| `code` | 每个文件读为一条记录，保留缩进和行尾。目录来源需指定 `extensions`，例如 `[".py", ".pyi"]`。 |

文本来源的 `encoding` 默认为 `utf-8`。`auto` 根据 BOM 或 UTF-8 兼容性选择解码方式，置信度写入统计和 Excel 报告。其他编码可显式指定，例如 `gb18030`。

`field_mapping` 以原字段为键、目标字段为值，例如 `客户提问: question`。常用目标字段包括 `question`、`answer`、`messages`、`text`、`role` 和 `metadata`。消息子字段可映射到 `messages.role` 和 `messages.text`。通过 `role_mapping` 可声明来源自定义角色。`sample_type` 支持 `single`、`multi` 和 `unknown`。识别到明确的问答边界时，标准化模块可以从 `unknown` 推断样本类型。

## 按来源配置规则

```yaml
sources:
  - source_id: python_files
    path: corpora/python
    format: code
    extensions: [".py", ".pyi"]
    audit_rules: [python_syntax]
  - source_id: troubleshooting
    path: corpora/code_questions.jsonl
    format: jsonl
    field_mapping: {prompt: question, response: answer}
    audit_rules: [dialogue_pair]
    required_fields: [dataset_split, license]
```

`python_syntax` 适用于完整 Python 样本，使用 AST 做语法检查。包含错误示例或不完整代码片段的数据集可选用自己的规则。`required_fields` 检查原始顶层字段是否存在且有值，数值 `0` 和布尔 `false` 均为有效值。`--rules` 可在各来源已配置的规则中再做筛选。命中质量规则只作标记。

从仓库根目录执行以下命令，可运行规则并跳过报告文件和汇总输出。

```bash
uv run --no-project --with-requirements data/data_auditor/requirements.txt python -m data.data_auditor.audit --config sources.yaml --no-reports
```

## 输出

| 文件 | 内容 |
| --- | --- |
| `findings.jsonl` | 规则事件、行级失败和来源错误。明细保留来源定位，证据与自由文本原因会脱敏。无规则且无读取或标准化错误时，此文件为空。 |
| `statistics.json` | 样本数量、各来源数据、规则覆盖、编码及耗时等。`records.total` 包含可定位的损坏记录，文件或来源级错误单独统计。`samples.no_rules` 表示标准化成功但未执行规则的样本。 |
| `report.xlsx` | 与 JSON 对应的汇总工作簿。 |

报告默认写入 [outputs/](outputs/)，每次运行生成一组新报告。规则命中率以 `hit + pass` 为分母。语言混杂、重复候选和异常率依赖显式分类信号，未分类时比率为空。

## 测试

~~~bash
uv run --no-project --with-requirements data/data_auditor/requirements.txt --with pytest \
  python -m pytest data_auditor/tests
~~~
