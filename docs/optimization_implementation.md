# NanoChat 数据与训练优化：实现和验收

本方案以当前工作区为准。Python 命令在 WSL Linux 中运行，例如先进入
`/mnt/d/Python/nanochat`。已有未提交改动属于工作区的一部分，实施前应记录
`git status`、提交号、数据指纹和运行参数。

## 训练目标与边界

- Base 的 `--independent-documents` 将跨文档 BOS 目标设为 `-1`，并隔离
  Attention 和 Smear。该模式使用显式分段 Mask 的 SDPA，默认关闭；启用前测量
  显存和每秒有效监督 Token。`--reset-document-positions` 是独立的 RoPE
  对照实验开关，只有独立文档模式下可用。
- SFT 的 `--isolate-conversations=1` 和
  `--reset-conversation-positions=1` 分别控制会话隔离与位置重置。
  完整 Epoch 按 TaskMixture 的逻辑条目 ID 覆盖；有意重复的任务实例是不同条目。
- Base 与 SFT 的梯度均按整个累计窗口、所有 Rank 的最终有效 targets 归一化。
  本地零目标 Rank 贡献可归约的零梯度；只有全局累计窗口零目标才不更新。
  FP16 溢出会重试同一完整窗口，重试失败不会推进成功更新进度。

## 数据版本、审计和缓存

转换器记录 `sample_id`、来源、领域、原文与规范化 SHA256、完整拒绝原因，
并输出可验证的分片字节 SHA256 和清洗指纹。精确重复策略可选
`audit`、`drop`、`error_cross_split`；默认只审计。近重复命令只输出人工复核候选。
读取大型 JSON 与 XLSX 来源时，WSL 环境还需安装可选包 `ijson` 与
`openpyxl`（例如 `uv sync --extra gpu --extra data`）；常规 Parquet
训练路径无需这两个包。

```bash
.venv/bin/python -m data.cli verify --dataset-dir /data/converted/corpus --reject-cross-split
.venv/bin/python -m data.cli near-duplicates --dataset-dir /data/converted/corpus --max-docs 1000
.venv/bin/python -m data.cli quality-review --dataset-dir /data/converted/corpus --output /data/review.jsonl --per-group 20 --include-accepted-text
.venv/bin/python -m data.cli quality-review-labels --review-file /data/review.jsonl
.venv/bin/python -m data.cli token-cache-build --dataset-dir /data/converted/corpus --tokenizer-dir /data/tokenizer --output-dir /data/token-cache
.venv/bin/python -m data.cli token-cache-verify --dataset-dir /data/converted/corpus --tokenizer-dir /data/tokenizer --cache-dir /data/token-cache
```

`quality-review` 按领域分别从保留和拒绝的样本中可复现抽样。输出中的
`should_keep` 初始为 `null`；人工改为 `true` 或 `false` 后，
`quality-review-labels` 才会计算各领域已标注样本的误删和误收比例，并列出分母。
转换器没有保留被拒绝样本的原文，复核时可根据来源文件、行号和哈希查找原文；
`--include-accepted-text` 只对保留样本输出文本。没有标注的领域不会推测误删率。

Base loader 在启用离线 Token 缓存时验证源语料、Tokenizer 和缓存字节，
仍使用原有行组打乱、Best-Fit 装箱与物理引用恢复。`--token-cache-dir`
应与重复的 `--dataset-path` 一一对应。离线缓存不能与 Row Group 解码缓存
或字符长度限制同时启用。解码 LRU 的容量由 `--row-group-cache-mib`
控制，默认 0。装箱缓冲区可用 `--packing-buffer-size` 调整。

无 manifest 的旧 Parquet 语料在新 Base 运行中按完整分片字节 SHA256 绑定；
旧 checkpoint 的数据身份策略按其保存状态恢复并给出提示。跨 split
精确重复可用 `--reject-cross-split-duplicates` 作为启动门槛。

可选的 `--bad-sample-policy=skip` 会记录来源、行组、行号与拒绝原因；
默认 `error`。`--max-document-chars`、`--max-document-tokens`
为显式阈值，整轮无可用监督时会有限结束。

## 成功更新与混采统计

Base 的 `--track-packed-refs` 在 checkpoint 中记录全局累计的输入、有效目标、
裁剪、边界、拒绝计数，以及按来源/领域的有效监督 Token。
`--exposure-audit-dir` 进一步把每个样本的读取、装箱、反传尝试和成功更新曝光
写入每 Rank 独立的 SQLite。FP16 失败尝试只增加前三类计数；整窗最终成功后
一次性提交审计记录，恢复时按 checkpoint 步数回退重放。可以用
`ExposureAudit.stage_report()` 查看物理文档的四阶段计数。早期版本的审计库
不含这些阶段数据；恢复这类运行时应另设新的审计目录，不能把旧库当作完整的
四阶段记录。训练中途的加载异常会在优化器汇总前同步到所有 Rank 并一致退出。
SFT checkpoint 分别记录读取、装箱、反传尝试和成功更新曝光，并按任务/来源
统计成功监督 Token。

```bash
.venv/bin/python -m scripts.mix_calibration --checkpoint-meta /path/meta_000100.json --targets-json /path/desired.json --field domain
```

混采工具输出观察占比、候选倍率和重复曝光诊断；候选权重只用于下一轮固定预算
消融，不会自动改变当前训练。分任务早停需要稳定的逐任务验证曲线及下一 Epoch
映射切换协议，当前不自动停用任何任务。

## 恢复与公共评测

Base 保存数据装箱游标、打乱种子、目标边界策略、优化器和 FP16 GradScaler。
Base checkpoint 还绑定验证分片的完整字节指纹；`base_eval --eval=bpb`
默认校验 val 与保存时一致，独立外部验证可显式传
`--allow-different-val-data`。
SFT 以 `--save-every N` 保存成功更新边界，以 `--resume-step K` 恢复每 Rank
装箱缓冲、置换进度、优化器、缩放状态和曝光计数；恢复时核对 train、val、
启用的 test 数据字节指纹及运行配置。

比较不同训练目标时，应固定验证语料、输入上下文、目标集合、截断、装箱缓冲、
Mask、RoPE 位置策略、Tokenizer 和生成参数；将共同评测协议的结果与各训练
策略自身的 Loss 分开报告。BPB 只按全 Rank 汇总后的有效文本字节计算；
SFT 另报告所有监督目标的 CE 和 Assistant 结束标记准确率。
固定领域与未见样本的自由生成评测可用 `scripts.fixed_eval`，用题集字节 SHA256、
输入上下文、提示渲染代码、Tokenizer、生成设置和训练哈希检查锁定比较协议。
见 [固定评测说明](eval_protocol.md)。实际中文、数学、逻辑、代码和指令题集仍需
人工选题、定答案与核对评分；精确哈希检查不能证明改写题没有泄漏。

## 验收命令

```bash
.venv/bin/python -m pytest -q tests
.venv/bin/python -m pytest -q data/tests
```

性能方案的采用以端到端有效监督 Token/s、显存、磁盘和分域 BPB/任务效果为准。
CPU 输入阶段微基准不能替代整训结果。当前只在单 GPU 环境可做 CUDA 烟测；
多 GPU CUDA、真实 FP16 溢出和大语料长期续训仍需独立验收。
