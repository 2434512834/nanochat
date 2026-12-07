# 持续学习

历史 JSONL 的 `metadata.reviewed` 为 `true` 时才可进入回放，建议提供 `domain` 与 `task`。回放按领域与任务轮转选择，同时受行数和实际 JSONL 字节数约束。

```powershell
python -m scripts.data.build_continual_replay --history D:/corpora/old.jsonl --new D:/corpora/new.jsonl --validation D:/corpora/val.jsonl --test D:/corpora/test.jsonl --max-replay-rows 400 --max-replay-bytes 1048576 --output D:/corpora/mixed.jsonl --report D:/reports/replay.json
```

将 `mixed.jsonl` 与独立验证集交给 SFT。从父模型启动一个新训练标签。使用相同套件、推理配置和种子生成两个含 `metrics` 的报告。阈值文件以指标为键，例如 `{"safety_false_refusal_rate":{"direction":"lower","max_regression":0.02}}`。

```powershell
python -m scripts.evaluation.continual_gate --baseline D:/reports/baseline.json --candidate D:/reports/candidate.json --thresholds D:/reports/thresholds.json --decision D:/reports/decision.json --active D:/reports/active.json
```

晋升要求两份报告引用可读取的编号 Checkpoint，并校验模型 SHA256 与 Tokenizer 指纹。可用 `--base-dir` 指定制品根目录。已有 active 指针时，本次 baseline 必须匹配当前 `candidate`。同一路径的晋升由 `.publish.lock` 文件串行保护，并发调用会返回文件已存在错误。若进程意外终止后残留锁，确认没有正在发布的进程再清理。指标或基线不通过时退出码为 2，决策文件保留比较和 Checkpoint 身份。消费者可读取 active 文件中的 `candidate` 选择模型。
