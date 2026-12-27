# 文本审计

读取一个或多个语料来源，将记录映射为统一的样本结构。默认执行空白文本和 Unicode 完整性检查。读取和字段映射保留原始文本。

## 先看结构，再写清洗规则

在 WSL 仓库根目录直接检查两份随仓库提供的中文数据。命令流式扫描各来源，向终端输出 JSON，不生成报告文件，也不打印正文。

```bash
.venv/bin/python -m data.data_auditor.audit --structure --config data/data_auditor/sources.zh.yaml
```

1. 先看 `fields`。路径 `$.messages[].content` 统计数组元素里的内容类型，`$["a.b"]` 表示键名本身含点。数组内按元素计数，未能映射的记录也参与字段统计。每个来源最多展示 128 个路径，深度最多 6 层，路径最多 256 个字符。超限时 `fields_truncated` 为真。字段名会显示，使用动态键的语料应注意键名本身是否敏感。
2. 用 `layouts` 确认正文、问答、消息列表或交替话轮。从 `roles`、`message_counts`、`by_type` 查看角色、每条消息数和完整问答轮数。超过 32 条消息的记录归入 `33+`。一问一答后还有一个未答提问时，保留三条消息，按一组完整问答推断为 `single`。
3. 查看 `issues` 和 `rule_hits` 再决定规则。普通文本缺少角色很常见。按消息逐行存储的对话也可能需要先按会话分组。遇到未知列、读取失败或映射失败，应先查原始结构。审计不会自动修改数据或替你设置清洗阈值。

| 审计看到的结构 | 审计配置 | [转换配置](../parquet/README.md)或处理方式 |
| --- | --- | --- |
| 嵌套正文 `$.doc.body` | `field_mapping: {doc.body: text}` | `text_field: doc.body`，按领域选择 `quality_rules` |
| 偏好对 `prompt/chosen/rejected` | `field_mapping: {prompt: question, chosen: answer}` | 如只需要正例正文，使用 `text_columns: [prompt, chosen]`。偏好训练保留原始三列和拆分 |
| 交替发言的字符串数组 | `record_type: dialogue_turns` | 同样声明 `record_type: dialogue_turns`，转换时加 `--preserve-turns`。数组位于对象的 `turns` 列时，审计加 `field_mapping: {turns: messages}`，转换加 `text_field: turns` |
| `messages` 或 `conversations` 对象数组 | 支持 `role/content`、`from/value`，可指定 `role_mapping` | 保留角色和工具消息。通用转换器的 `dialogue_turns` 只接收字符串数组 |

显式正文映射优先。如果指定的正文列缺失或为 null，不会改用其他问答列。自动识别会跳过其他结构补齐的 null 列。只有已知字符串列表按用户、助手交替存储时才声明 `dialogue_turns`。可选规则 `dialogue_pair` 会标记颠倒、缺失、空白的问答和未答尾问。清洗 LCCC 时可以保留带尾问的原文，SFT 加载器只读取完整问答。

## 核对多列正文

在审计和转换中使用相同的 `text_columns`，可以逐列检查哪些内容进入最终正文。下面的配置适用于扩展名为 `.json`、每行一条记录的指令数据。将路径换成实际目录。审计路径默认相对于仓库的 `data/`，转换路径相对于 `--dataset-path`。

~~~yaml
sources:
  - source_id: instructions
    path: instructions
    format: json
    json_layout: lines
    text_columns: [instruction, input, output]
datasets:
  - name: instructions
    path: instructions
    json_layout: lines
    text_columns: [instruction, input, output]
    quality_rules:
      required_text_columns: [instruction, output]
~~~

`--structure` 中的 `column_states` 按列统计有正文（`visible`）、空白（`blank`）、空值（`null`）、缺列（`missing`）与类型不符（`invalid`）。`fields` 仍统计原始结构，包含未选择的列。拼接后的样本归为 `text`，需要检查问答角色时另用 `field_mapping`。若指定 `record_type: dialogue_turns`，只允许选择一列字符串数组，结构中记为 `array`。

普通文本按列顺序用换行连接，跳过空值和纯空白，保留有效列中的空格与换行。缺列和非字符串值会使记录无法映射。所有列都为空时，审计命中 `empty_text`，转换会拒绝该行。只有显式配置 `required_text_columns` 才会拒绝拼接后仍有正文但必填列为空的记录。示例中 `input` 可空，`output` 必填，拒绝日志的 `empty_columns` 只列字段名。

## 用固定语料核对结果

[测试语料和配置](../tests/corpora/pipeline.yaml)共 100 条。每条用 `case` 标识，预期命中、拒绝和隔离原因单独写在[回归测试](../tests/test_corpus_cases.py)里。这样可以先看结构，再沿同一批数据检查规则。以下命令均在 WSL 仓库根目录执行。

~~~bash
.venv/bin/python -m data.data_auditor.audit --structure --config data/tests/corpora/pipeline.yaml
.venv/bin/python -m pytest -q data/tests/test_corpus_cases.py data/tests/test_corpus_formats.py \
  data/tests/test_corpus_contracts.py data/tests/test_text_pipeline.py data/tests/test_dialogue_overlap.py \
  data/tests/test_dialogue_reconciliation.py data/tests/test_text_columns.py
.venv/bin/python -m pytest -q -s data/tests/test_corpus_cases.py -k outputs
~~~

最后一条命令只展示合成语料。每行列出样本标识、实际去向或原因和可见转义的原文。拒绝记录的原文由测试按源文件和行号取回。测试在 pytest 临时目录生成 Parquet，逐条比对原文、换行、话轮、拆分和 SFT 消息。

跨集重合会列出具体命中项。例如 `prompt_vs_test` 表示首问与测试集重合，回答可能不同。任何更长的相同对话前缀也会命中首问，因此只需要保存首问索引。后续提问单独相同、开头不同的两段对话不会因此被隔离。`sft_vs_val` 表示去掉未答尾问后的完整问答与验证集重合。`turns_vs_test` 比较全部话轮，`flat_vs_test` 比较拼接后的文本。跨集比较时使用 NFKC 规范化并忽略空白，写出时保留原文。一条记录可以同时命中多项，统计隔离条数时只算一次。

[跨集对话测试](../tests/test_dialogue_overlap.py)用短对话穷举所有提问前缀，核对实际命中和对应的留出样本 ID。运行下列命令可以查看合成对话的收录结果、隔离原因和原始换行。

~~~bash
.venv/bin/python -m pytest -q -s data/tests/test_dialogue_overlap.py
~~~

同一训练集内，回答不同或代码缩进不同的记录可以同时保留。训练集的联系方式规则按每条发言独立检查，匹配时忽略 U+200B 和 U+FEFF。`微信号：______` 这样的表单留白不会单独触发广告规则。验证集和测试集不使用这条训练过滤规则。

[配置和产物回归](../tests/test_corpus_contracts.py)检查选列、清洗规则和各分区行数。审计与转换都会拒绝同一 YAML 映射中的重复键，允许通过 `<<` 继承默认配置再显式覆盖。混合 JSON 来源指定正文列或问答列时，缺少这些列的裸字符串和字符串数组仍计入字段分布，并标记为 `unmapped_record`。

| 输入 | 预期结果 |
| --- | --- |
| 34 条嵌套正文 | 保留 23 条，拒绝 11 条。替代字符占比恰好 10% 时保留，超过时拒绝。同一条可命中多个原因 |
| 45 条对话 | 保留 26 条，隔离 19 条。完整原文保留尾问，SFT 只读 28 组完整问答 |
| 15 条角色消息和 6 条 Python 代码 | 仅检查结构和规则，覆盖工具消息、角色缺失、多模态字段和语法错误。代码只做语法解析 |

[跨格式测试](../tests/test_corpus_formats.py)另将 8 种文本片段与 8 种分隔符组合，分别写入 JSON、JSONL、NDJSON、CSV、TSV 和 Parquet。检查同一条文本在各格式下读到的 UTF-8 字节、源位置和规范化哈希。CSV 与 TSV 的位置按物理起始行计算，包含带引号的多行正文。

如果审计和转换选择同一列，可以在两处都配置 `text_field: doc.body` 或 `record_type: dialogue_turns` 配合 `text_field: turns`。显式指定 JSON 字段后，缺列的记录、裸字符串和裸数组会被标为异常。顶层每条记录本身就是话轮数组时，省略 `text_field`。只含空白、BOM 和 U+200B 至 U+200D 的内容按空白处理，夹在有效文本中的这些字符原样保留。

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
`0` | 处理过程没有记录或数据源错误。规则命中本身不会改变退出码。
`1` | 存在数据源、记录或规则执行错误，或启用的严格覆盖、转换对账未通过。读取不完整时，结构统计只代表已读到的内容。
`2` | 配置整体无效、输出与输入冲突，或报告发布失败。请查看终端错误。

## 配置来源

每个来源需要唯一的 `source_id`，启用的来源还要填写 `path` 和 `format`。配置使用 UTF-8。相对数据路径从仓库的 `data/` 目录解析。目录来源会递归读取对应扩展名的文件。

| 格式 | 读取选项 |
| --- | --- |
| `json` | 默认识别顶层对象或数组。可通过 `json_layout` 指定 `object` 或 `array`，通过 `records_path` 指定嵌套数组，如 `data.records`。字段名包含点时可用键列表。扩展名为 `.json`、实际每行一个 JSON 的来源可在审计与转换两处指定 `json_layout: lines`，不能与 `records_path` 混用。 |
| `jsonl`、`ndjson` | 按行读取并保留行号。损坏行进入结果明细，后续行继续处理。 |
| `txt` | `text_mode` 支持 `line`、`file` 和 `separator`。分隔模式需填写 `separator`，分隔符保留在前一条记录末尾。 |
| `csv`、`tsv` | 默认分别按逗号、制表符分列。可设置 `delimiter`、`quotechar`、`column_names` 和 `has_header`。无表头时需提供列名。 |
| `parquet` | 使用 `columns` 投影所需列，可设置来源的 `batch_size`。 |
| `code` | 每个文件读为一条记录，保留缩进和行尾。目录来源需指定 `extensions`，例如 `[".py", ".pyi"]`。 |

文本来源的 `encoding` 默认为 `utf-8`。`auto` 根据 BOM 或 UTF-8 兼容性选择解码方式，置信度写入统计和 Excel 报告。其他编码可显式指定，例如 `gb18030`。UTF-16 JSONL 在字节序明确时会按换行恢复单行内的非法代理码元。无法完成解码时报告来源读取不完整。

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

Parquet 使用 `columns` 时应保留 `required_fields` 所需的顶层列，否则该来源在扫描前报告配置错误。`preference_integrity` 可加入 `audit_rules`，独立校验原始字段 `prompt`、`chosen` 和 `rejected`，并报告原文或规范化后相同的正负例。需要指定实际审计正文时，可配置 `text_field` 或 `text_columns`。

`--strict-coverage` 在没有启用来源、来源没有适用规则结果、读取不完整或发生规则错误时返回非零。统计列出各来源的有效规则、运行数、适用数、错误数、未执行数和读取状态。普通规则命中仍只作标记。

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

`--findings-mode hits` 仅写入命中和错误事件，规则仍完整执行。`--no-reports` 跳过文件发布。在启用了报告的模式下，读取诊断包含 `error_scope`。闭合的 JSON 数组之后或根对象外层的损坏归为 `document`。旧的记录位置和汇总计数继续保留。

报告通过 `.audit-current` 一次发布。顶层历史文件名可继续用于读取单个文件。读取同一次运行的多个文件时，先固定生成目录，便可跨并发发布保持一致。`manifest.json` 提供运行 ID 和三个文件的 SHA256。先前发布的生成目录保留供已固定该目录的读者继续使用。

```bash
GEN=$(readlink -f "$OUT/.audit-current")
cat "$GEN/statistics.json"
```

### 对照独立审计和转换输入

用 `--conversion-config` 启用对账。审计相对路径使用 `--audit-root` 或默认的项目 `data/` 目录。转换相对路径使用 `--conversion-root` 或转换配置所在目录。审计来源可用 `conversion_dataset` 对应转换配置中的数据集名，也可用 `conversion_split` 声明其分区。

```bash
.venv/bin/python -m data.data_auditor.audit --config audit.yaml --audit-root "$AUDIT_ROOT" \
  --conversion-config conversion.yaml --conversion-root "$CONVERSION_ROOT" \
  --conversion-output "$CONVERTED" --output-dir "$OUT"
```

可省略 `--conversion-output` 只比较双方的文件覆盖、源位置、分区和选中文本摘要。提供转换目录时，也会校验其清单和分片，核对收录、规则拒绝和重复隔离。对账使用临时 SQLite 保存位置和摘要，在结束时复核输入文件的 SHA256。对账结果只包含计数。

## 检查清洗后的文本

通用训练清洗通过 `python -m data.cli clean` 运行。来源选项放在 `sources[].reader`。`text_field` 和 `text_columns` 优先决定正文，`record_type: dialogue_turns` 声明交替的话轮。含完整问答的尾问可保留在原记录里，SFT 只使用完整的助手回复。TXT 行读取保留原始导出文本的身份，同时也检查读取器去除行分隔符后得到的正文。

`--dry-run` 按原配置执行筛选和训练视图的 JSONL 可导出性检查。成功时 `export_validation: checked` 表明通过这项检查，实际写入时的磁盘和权限故障仍需在正式运行时检查。清洗配置错误退出 1，`BLOCKED` 退出 2。使用报告中的 `findings`、`rejected`、`quarantined`、`accepted` 分别检查规则命中、拒绝条数和实际产物。只有显式拒绝规则和强制隔离或结构条件影响放行。示例的 `web` 配置拒绝广告、HTML、重复字符和替代字符，`code` 配置避免把高数字密度当成拒绝理由。短回复的质量信号仍可单独核查。

Parquet 转换时，自动识别分区需要完整的 `train/`、`val/`、`test/`。不完整或使用 `validation/` 别名的布局需要显式 `split_files` 为三组文件指定归属，转换不会自动重新划入训练。无分区目录仍使用配置的 seed 和比例划分。确有授权对单一目录重新划分时，可明确将数据集路径指向该目录。

转换的 `duplicate_policy: drop` 可配合 `same_split_identity: raw`，让训练集内部按原文去重。对话需要 `--preserve-turns`，按完整话轮序列比较，保留大小写、空白、换行和未答尾问的差异。跨集保护继续使用所配置的规范化或会话隔离策略。旧的同集策略继续作为默认值。

近重复试扫和全扫共用候选 JSONL 与报告 JSON，每个转换版本只发布一组。已有文件或单个残留文件时，命令会保留它们并拒绝写入。报告发布后按报告绑定的 SHA256 读取候选。旧版全扫仍可读取以追溯历史结果，新的完整范围验收要求修正过阈值边界的版本。

从仓库根目录运行。测试在临时目录造数据，逐行核对实际写出的 Parquet、隔离区、拒绝原因、去重代表和加载器看到的问答。

```bash
.venv/bin/python -m pytest -q data/data_auditor/tests data/tests/test_text_pipeline.py \
  tests/test_lccc_isolation.py tests/test_clean_dialogues.py tests/test_check_clean_dialogues.py
```

已有对话清洗产物时，下面的 `VIEW` 指向含 `accepted/` 的目录。前两条检查文件完整性、话轮和跨集冲突。最后一条会打印每个分片前两条的正文预览，最多 200 字符，适合本地抽查。完整核对可参考 [逐行输出测试](../tests/test_text_pipeline.py)，用 `source_file` 和 `source_position` 找回原记录。

```bash
.venv/bin/python -m data.cli verify --dataset-dir "$VIEW/accepted" --reject-cross-split
.venv/bin/python -m scripts.check_clean_dialogues "$VIEW"
.venv/bin/python -m data.cli inspect --dataset-path "$VIEW/accepted" --sample-size 2
```

### 将收录区和隔离区与清洗输入逐条对账

默认回扫只读收录区。需要确认清洗过程没有丢失、复制或改写记录时，将 `SOURCE` 设为当初传给 `scripts.clean_dialogues` 的 Parquet 数据集目录，里面应当有 `manifest.json` 和 `turns` 列。`VIEW` 是这次清洗输出的根目录，包含 `catalog.json`。

~~~bash
.venv/bin/python -m scripts.check_clean_dialogues "$VIEW" --source "$SOURCE"
~~~

命令先回扫收录区，再按 `lccc-classified-v3` 的分片编号逐片检查。它按 `sample_id` 对齐行，核对全部输入列，检查每条输入是否恰好进入一个分区，并逐条比对隔离区和 `accepted/rejections.jsonl` 的来源、原因和命中项。即使所有记录都保留、没有隔离目录，也可以检查。运行时需要容纳一个原始分片及其对应输出和比对用的临时数据。

通过时，终端 JSON 中的 `reconciliation` 给出 `input`、`accepted` 和 `quarantine` 三项行数。检查失败时返回非零退出码和错误类别，输出不包含语料正文。对账从转换后的 Parquet 开始。转换前已经被拒绝的记录要查看转换目录中的 `rejections.jsonl`。对账检查记录去向和内容一致性，规则本身是否合理仍需根据[独立标注样本](../tests/test_corpus_cases.py)判断。

单独运行审计器测试也可使用以下命令。

~~~bash
uv run --no-project --with-requirements data/data_auditor/requirements.txt --with pytest \
  python -m pytest data/data_auditor/tests
~~~
