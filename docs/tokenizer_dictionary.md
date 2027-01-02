# nanochat 辅助词典实验

辅助词典存放在 [`rust/tokenizer_dictionary/`](../rust/tokenizer_dictionary/README.md)。

在 WSL 的项目根目录运行以下命令。候选与对照各使用 100 万主语料字符、相同的采样种子和预训练/SFT 配额，目标词表均为 6400。

```bash
.venv/bin/python -m scripts.experiment_config minimind3_64m_zero_native_dictionary --train-tokenizer
.venv/bin/python -m scripts.experiment_config minimind3_64m_zero_native_dictionary_control --train-tokenizer

d=data-local/minimind3_64m_zero
.venv/bin/python -m scripts.minimind_tokenizer_audit \
  --tokenizer-dir "$d/tokenizer_dictionary_8105_1m" \
  --baseline-tokenizer-dir "$d/tokenizer_dictionary_control_1m" \
  --baseline-tokenizer-dir "$d/tokenizer_v2" \
  --baseline-tokenizer-dir "$d/tokenizer_dictionary_1m" \
  --validation-data "$d/tokenizer-parquet" \
  --official-tokenizer "$d/official-tokenizer.json" \
  --output outputs/tokenizer_dictionary_8105_audit.json
```

训练脚本默认启用辅助词典。直接调用 `scripts.tok_train` 时，通过 `--no-auxiliary-dictionary` 关闭，通过 `--dictionary-char-budget` 调整预算。YAML 的 `tokenizer` 映射也支持 `auxiliary_dictionary` 和 `dictionary_char_budget`。实验目录中相同身份的训练产物可复用，改用新配置时通过 `--output-dir` 选择新目录。评估脚本要求输出文件名尚未使用。

主语料沿用原采样器和预算。补充语料在主语料之后单独送入 RustBPE，默认至多 18000 字符，同时受实际主语料字符数 1% 的上限约束。每个去重条目最多作为一个独立样本参与一次。字典包含《通用规范汉字表》一至三级全部 8105 字和 4566 个过滤后的高频双字词。较小预算下优先加入符号、数字和规范汉字，剩余预算按 Jieba 原始词频顺序加入双字词。导入和加载都根据 `no_jieba_excluded_words.txt` 过滤双字词。现有预分词正则已保留连续数字、中英文文字段，并在标点和换行处分隔，词典只影响训练时的合并频次。

双字词默认关闭。通过 `--auxiliary-two-character-words` 或在 YAML 中设置 `auxiliary_two_character_words: true` 可开启。实验配置 `minimind3_64m_zero_native_dictionary_jieba` 显式开启双字词，使用 200 万主语料字符和独立产物目录。下方结果对应此前只使用规范汉字的实验。

训练清单保存词典文件哈希、预算、实际比例和逐类覆盖率。审计报告对所有词表列出仍需多个 Token 的条目及其 Token 数。字节 BPE 需要从基础字节学习足够的合并才能把一个多字节字符编码为单 Token。字表里低频或未见于主语料的字只有一次补充观测，可能在固定词表预算下输给更高频的合并。多位数字还会与其他共享数字前缀的合并竞争。ASCII 单字符由基础字节直接覆盖。

## 全量规范汉字实验结果

扩展后的 6400 词表训练共纳入 8202 个去重条目、8259 字符，包含三个级别的全部 8105 个规范汉字。一级、二级和三级字的单 Token 覆盖分别为 1648/3500、8/3000 和 0/1605。所有字表条目和 2048 条独立 Val 文本均达到 100% 往返还原。新词表在 Val 上共消耗 303733 个 Token，首版和关闭词典对照分别为 303642 和 303836。生僻字参与了一次 BPE 训练，低频字仍主要通过多个 Token 无损表示。

## 首版实验结果（仅一级字表）

候选与关闭词典对照的主语料流 SHA-256 相同。候选补充了 3599 个去重条目、3656 字符，占主语料的 0.3656%。四个词表在独立 Val 分区的 2048 条文本、13 条专项探针及全部词典条目上均实现 100% UTF-8 往返还原。

| 单 Token 覆盖 | 候选 | 同条件关闭词典 | 原 nanochat v2 | MiniMind 官方 |
| --- | ---: | ---: | ---: | ---: |
| 一级汉字 | 1651/3500 | 1608/3500 | 1616/3500 | 1288/3500 |
| 中文标点 | 18/28 | 18/28 | 19/28 | 18/28 |
| 英文标点 | 15/15 | 15/15 | 15/15 | 15/15 |
| 阿拉伯数字 | 10/10 | 10/10 | 10/10 | 10/10 |
| 中文数字 | 16/30 | 15/30 | 17/30 | 12/30 |
| 常见多位数字 | 14/26 | 13/26 | 15/26 | 12/26 |
| ASCII 键盘符号 | 32/32 | 32/32 | 32/32 | 32/32 |

| Token 消耗 | 候选 | 同条件关闭词典 | 原 nanochat v2 | MiniMind 官方 |
| --- | ---: | ---: | ---: | ---: |
| 中文探针 | 45 | 45 | 41 | 48 |
| 英文探针 | 40 | 40 | 38 | 33 |
| 数学和数字探针 | 45 | 45 | 43 | 45 |
| 代码探针 | 99 | 99 | 93 | 76 |
| 26 个常见多位数字 | 39 | 42 | 38 | 43 |
| Val 2048 条 | 303642 | 303836 | 300571 | 327845 |

同条件启用词典后，一级汉字单 Token 覆盖增加 43 个，Val 减少 194 个 Token（约 0.064%）。候选仍比用约 1 亿主语料字符训练的原 v2 多消耗约 1.02% 的 Val Token。候选仍有 1849 个一级汉字需要多个 Token，例如「丁」「厂」「卜」各需 2 个。常见数字里 `2026` 需 2 个，`365` 需 3 个。逐项明细见审计 JSON 的 `dictionary_coverage`。
