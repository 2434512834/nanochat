# rustbpe

`rustbpe` 是 nanochat 的 Rust BPE 训练与批量编码扩展。它负责训练 mergeable ranks，并把安全的 tokenizer sidecar 交给 nanochat/tiktoken 推理链路使用。

## 本地构建

```bash
uvx maturin develop --release
```

## Python API

```python
import rustbpe

tokenizer = rustbpe.Tokenizer()
tokenizer.train_from_iterator(
    ["第一段训练文本", "second document"],
    vocab_size=4096,
    memory_limit_bytes=8 * 1024**3,
)

token_ids = tokenizer.encode("hello world")
assert tokenizer.decode(token_ids) == "hello world"
batch_ids = tokenizer.batch_encode(["text one", "text two"])
```

主要接口：

- `train_from_iterator(texts, vocab_size, buffer_size=8192, pattern=None, memory_limit_bytes=None)`
- `encode(text)` / `decode(ids)`
- `batch_encode(texts)`
- `get_pattern()`
- `get_mergeable_ranks()`

`pattern=None` 使用与 Qwen3 `tokenizer.json` 完全相同的预分词正则，其中
`\p{N}` 会把每个 Unicode 数字字符单独隔离。自定义正则必须覆盖输入的全部
UTF-8 字节；运行错误或覆盖缺口会直接失败，不会静默丢弃文本。
`vocab_size=256` 表示仅使用基础字节词表。`memory_limit_bytes` 是训练中的
硬内存上限。`decode(ids)` 与 Qwen3 的 `errors="replace"` 一致，会把不完整
UTF-8 token 替换为 `�`；完整 token 序列仍应无损 roundtrip。
