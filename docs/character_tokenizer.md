# 独立字符级分词器实验

字符文件是 UTF-8 纯文本，每个字符（包括汉字、数字、标点、换行）进入词表后占一个 token。未收录字符用 UTF-8 字节回退，解码仍可还原。输入按 NFC 归一化；`<|im_start|>` 等 11 个协议标记单独保留，但普通文本不会把同形字符串识别为控制 token。

```bash
python -m scripts.char_vocab \
  --characters configs/character_vocab.example.txt \
  --output /tmp/nanochat-char-vocab.json
```

将 `--characters` 换成自己的字符表。命令不读取训练语料，不执行 BPE 训练；输出已存在时会拒绝覆盖。可以用 `CharacterTokenizer.from_file(path)` 读取文件，再调用 `encode_ordinary`、`decode`、`encode_special` 和 `get_vocab_size`。

这是独立的实验格式。当前 `base_train`、`chat_sft` 和数据指纹链仍要求原有 BPE 目录结构；不能直接将这个 JSON 当作它们的 tokenizer 目录。若要做 Base/SFT 对照实验，需要另外在训练、数据和 checkpoint 加载入口增加显式 tokenizer 类型选择与指纹校验，并从头训练新权重。
