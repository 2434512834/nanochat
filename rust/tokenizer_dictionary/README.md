# 分词器辅助词典

词典版本为 4。文件采用 UTF-8、无 BOM，每行一个条目。三个级别共 8105 个不同的规范汉字。

| 文件 | 来源 |
| --- | --- |
| `chinese_chars.txt` | 国务院 2013 年公布的《通用规范汉字表》一级字表。采用 [固定版本的逐字转录](https://github.com/shengdoushi/common-standard-chinese-characters-table/blob/9c450ebdc4680820010745a6f1078562127739bf/level-1.txt)，共 3500 字。 |
| `chinese_chars_level_2.txt` | 同版二级字表，共 3000 字。[逐字转录](https://github.com/shengdoushi/common-standard-chinese-characters-table/blob/9c450ebdc4680820010745a6f1078562127739bf/level-2.txt) |
| `chinese_chars_level_3.txt` | 同版三级字表，包括人名、地名和科技用字等，共 1605 字。[逐字转录](https://github.com/shengdoushi/common-standard-chinese-characters-table/blob/9c450ebdc4680820010745a6f1078562127739bf/level-3.txt) |
| `chinese_punctuation.txt` | 项目人工选取的常用中文标点。 |
| `english_punctuation.txt` | 项目人工选取的常用英文及 ASCII 标点。 |
| `arabic_digits.txt` | ASCII 0–9（U+0030–U+0039）。 |
| `chinese_numbers.txt` | 项目人工选取的中文数字、计数单位及财务大写数字。 |
| `common_numbers.txt` | 项目人工选取的常见多位数字组合。 |
| `keyboard_symbols.txt` | ASCII 图形字符 U+0021–U+007E 中的全部 32 个非字母、非数字符号。 |
| `jieba_two_character_words.txt` | 从 [Jieba 官方默认词典](https://github.com/fxsjy/jieba/blob/67fa2e36e72f69d9134b8a1037b83fbb070b9775/jieba/dict.txt)提取词频 ≥ 1000 的双字词，过滤后剩 4566 个。按词频降序去重，每个词由两个规范汉字组成。上游许可见 [LICENSE-jieba.txt](LICENSE-jieba.txt)。 |
| `no_jieba_excluded_words.txt` | 手工标记的双字词排除表。导入高频词和训练加载时都按整行词条过滤，可直接添加新的排除词。 |

一级、二级和三级字表文件的 SHA-256 依次为

- `79a6c710013cc86617d5db65871f59b2d67dee72415d380a2cc7145a51450fe4`
- `d597a6e99ea7b8c41215081f824c6e8587bf1c9a3f45fb13086a826306789785`
- `07d56028266ddca9ceb078f708fc24f1b182492b3fc93b81ac24c3e6a17813a5`

Jieba 原始词典文件的 SHA-256 为 `7197c3211ddd98962b036cdf40324d1ea2bfaa12bd028e68faa70111a88e12a8`。

训练清单记录所有文件实际读取的哈希。加载保留原字符，训练时跨文件去重。排除表仅过滤双字词辅助语料；出现在主语料里的同一组合仍可由 BPE 学习。
