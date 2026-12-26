# 自回归候选选择

[验证记录](../../实验报告/模型与能力验证/ar_validation.md) 说明哪些结果已复现。新接口只处理调用方明确给出的候选，不修改普通生成、采样、训练损失、KV 或权重。适合已知可选项、任务方提供的草稿或独立生成的备选回答。开放问题不要强行限定选项。

## 从检查点调用

在云端 Linux 项目根目录激活现有环境，使用原生模型目录及已发布的步号。

```bash
python -m scripts.rank_replies --source-dir "$SOURCE" --source-step "$STEP" \
  --prompt '请保留两项事实：奶奶爱吃葡萄。她每天摘些放桌上。' \
  --choice '奶奶爱吃葡萄。' \
  --choice '奶奶爱吃葡萄，每天摘些放桌上。' \
  --choice '奶奶每天摘葡萄放桌上，也爱吃葡萄。' \
  --require 爱吃 --require 每天 --require 桌上
```

每条候选按原生用户和助手边界分词，得分包含助手结束符。不同续写不共享可变状态。输出中的 logp 是整条候选的条件对数概率，tokens 包括结束符。score 默认为 logp，设置 `--length-power a` 后除以 token 数的 a 次方，a 在 0 到 1 之间。原始总分可能偏向较短文本。这个量不表示事实可靠性。

- **有完整首答时**，用 `--draft` 传入。若逐字匹配合法选项则直接保留，返回 retained，跳过模型评分。仅在回答正常结束时使用，勿传截断片段。这种方式会保留错误但合法的首答。
- **没有首答时**，只对通过条件的不同候选打分。全部不合格返回 empty。前两名分差不大于 `--min-margin` 时返回 ambiguous，两种情况的 answer 都为 null。单个合法候选没有可比较的分差。
- `--require`、`--forbid` 可重复，用于字面约束。`--max-chars` 按 Python 字符计数。词语出现不保证事实、否定或语义角色正确。选项可能不全时先补全选项，或显式提供“信息不足”等合适的选项。
- 默认每次评分一条。若有足够显存，可用 `--batch-size 8` 按处理长度分组。同一批次每次投影最多 `--projection-chunk 128` 个目标位置。BF16 合批可能改变近分候选的次序，要求复现时保留串行和相同运行条件。
- Python 调用示例为 `engine.rank_replies(prompt, replies, draft=completed, check=allowed)`，其中 allowed 只接收候选文本并返回布尔值。调用方负责在空结果时补问或重新生成。评分不会自动提交候选，也不支持用重排结果替代原策略的 RL 采样概率。

## 复现实验

当前版本只训练普通 GPT。Top-4 概率反馈与额外隐藏状态读出已删除。旧版三分支结果为历史记录，请勿与新版单分支结果混用。

```bash
mkdir -p outputs/ar
python -m experiments.ar_lab.experiment --out outputs/ar/cpu.jsonl
python -m experiments.ar_lab.compare_phrases outputs/ar/fruit.jsonl
python -m experiments.ar_lab.summary outputs/ar/cpu.jsonl outputs/ar/fruit.jsonl
python -m experiments.ar_lab.events --out outputs/ar/first.jsonl
python -m experiments.ar_lab.events --out outputs/ar/second.jsonl
python -m experiments.ar_lab.event_summary outputs/ar/second.jsonl --replay outputs/ar/first.jsonl
python -m experiments.ar_lab.bench --source-dir "$SOURCE" --source-step "$STEP"
```

使用新文件名。前两组按附件方案在云端 CPU 复现。事件实验使用当前训练分词器和 A800，比较自由生成、逐 token 限制、完整打分和仅修复非法首答。示例按 512 词表的实测配置设计，使用其他分词器前重新核对长度与共享前缀。summary 校验三种子三检查点的固定协议。计时请和质量结果分开看。
