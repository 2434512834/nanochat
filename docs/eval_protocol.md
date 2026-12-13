# 固定领域与未见样本评测

`scripts.fixed_eval` 读取本地 JSONL 题集，逐题独立、贪心生成答案，记录每题结果、
分领域正确率与 `fixed`/`unseen` 切片正确率。它不会下载题集，也不会自动把训练
数据当作评测题。正式报告应由人工审核中文、数学、逻辑、代码及指令遵循题的
题意、答案和评分方法。

每行是一道题，示例：

```json
{"id":"math-001","domain":"math","slice":"unseen","metric":"numeric_last","messages":[{"role":"user","content":"7 加 8 等于多少？只写数字。"}],"answer":"15","source_hashes":["将此处替换为原始来源文本的 SHA256"]}
```

- `id` 在整个文件中唯一。`messages` 是实际输入上下文，可以包含开头的
  `system` 消息，之后交替出现 `user` 与 `assistant`，最后必须是 `user`。
  目标 `answer` 不会放进模型提示词。
- `metric=exact` 对答案和生成文本作 Unicode NFC 与首尾空白标准化后严格比较。
  `numeric_last` 用生成文本中的最后一个十进制数字比较；这是数值题的便捷规则，
  不适用于要求证明过程、代码执行或复杂格式的题。代码题若只用 `exact`，
  只能解释为文本匹配，不能称为功能正确率。
- `unseen` 题必须提供来自原始题目来源的 `source_hashes`，并传入对应训练集
  哈希，程序拒绝精确哈希重叠。它只能证明给定哈希口径下没有完全相同的来源；
  改写、模板变化和语义泄漏需要另外审核。

先把题集固定为只读版本，记录其完整文件 SHA256。以下命令在 WSL 的项目根目录
运行：

```bash
sha256sum /data/eval/domain-suite.jsonl
.venv/bin/python -m scripts.fixed_eval \
  --source sft --suite /data/eval/domain-suite.jsonl \
  --suite-sha256 <上一步输出的64位哈希> \
  --train-dataset-dir /data/converted/corpus \
  --max-new-tokens 128 --output /data/eval/results/model-001.json
```

`--train-dataset-dir` 可重复传入多个转换后数据集根目录；每个 `train`
Parquet 分片需要 `raw_sha256` 或 `normalized_sha256` 列。有 manifest 的数据集
会先校验分片字节。也可以传 `--train-hashes`，文件每行一个小写 SHA256。
有 `unseen` 题但没有训练哈希时评测会拒绝运行。
当前精确重叠检查会把训练哈希集合载入内存；超大语料需预留相应 CPU 内存，
或先在容量足够的机器上完成检查并保存报告。

每题单独渲染对话，以新请求重置位置，不进行 Packing 或截断；超过模型上下文
上限时报错。生成固定为 `temperature=0`、`top_k=None`、单样本，直到
Assistant 结束标记、BOS 或 `max_new_tokens`。报告保存完整题集 SHA256、
Tokenizer 指纹、提示渲染代码指纹、实际 Attention 后端、生成与上下文设置。
`protocol_sha256` 用于比较同一协议下的不同 checkpoint；`run_sha256`
额外包含 checkpoint ID。逐题结果带提示 Token 指纹、目标、生成文本与得分，
可以人工复核。报告同时包含领域与切片的交叉统计。已有结果文件默认拒绝覆盖；
确需替换时显式传 `--overwrite`。比较模型时还应固定题集、模型之外的全部参数，并单独报告
训练策略自身的 Loss 与共同协议下的结果。
