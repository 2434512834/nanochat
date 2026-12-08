# BASE 泛化评测证据

## 审计与改动

仓库已有 13K 中文 tokenizer、Dense BASE 训练、收集训练预算的 profile、继续预训练和独立行为评测。现有短程证据适合验证执行与数据口径。数据规模、配方效果、长程泛化和能力保持需要独立实验。本批沿用现有模型和训练设置。

此前普通 `base_eval --eval bpb` 报告的 suite 记录目录路径和预算，实际切片换掉后路径可以保持相同。新版在输出报告时按文件内容绑定 train、val 或 heldout 指纹，并将同一收据交给 Parquet 加载器核验。目录位置单独记录在报告配置里。Tokenizer、计算精度、设备类型和 rank 数进入 BPB 推理协议。

报告保留每个 split 的 Token 槽位、监督 Token、实际计分 Token 和字节数，并在 train/val 同时存在时提供 `generalization_gap_bpb = val_bpb - train_bpb`。该差值还受 train 与 val 文本难度、分布和采样影响，需与两侧 BPB 一起解读。旧报告如需用于严格对照，先用同一版本评测器重跑两份。

```bash
python -m scripts.evaluation.base_eval --eval bpb --source base --model-tag mini \
  --step 12 --device-type cuda --device-batch-size 1 --split-tokens 2048 \
  --data-dir /hy-tmp/nanochat-branch-review/round5-base/corpus \
  --output /data/experiments/step-12.json
```

## 云端回测

RTX 5060 Ti 单卡 BF16。使用同一次 LCCC-base 短训保存的第 1 和第 12 步 checkpoint，固定 13K tokenizer、序列长度 128、种子 42 和每集合 2,048 个 Token 槽位。输入为 `round5-base/corpus` 的 128 行训练和 64 行验证切片。

| Checkpoint | Train BPB | Val BPB | Val − Train |
| --- | ---: | ---: | ---: |
| 第 1 步 | 2.976624 | 3.537570 | 0.560946 |
| 第 12 步 | 2.969300 | 3.537179 | 0.567879 |

实际计分为训练 2,032 Token、验证 2,009 Token。两份报告的评测身份一致。仅在独立测试目录替换同名验证 shard 后，训练指纹保持一致，验证及评测套件指纹变化，现有回归比较器拒绝把替换后的报告与基线比较。

相关测试 14 项通过。报告与回测摘要在云机 `/hy-tmp/nanochat-phase5-bpb.I4IWbplQ/`。本批未启动新训练。验证 BPB 的微小变化与差值扩大只描述这一组小样本，无法支持通用能力提升、过拟合判定或规模曲线。
