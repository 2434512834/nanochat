# 精度对照实验

同一份数据、随机种子、优化步数、全局 token batch 和额外 BASE 参数用于 P01–P04。四组分别写入独立的 base directory。先生成计划：

```sh
python -m scripts.precision_experiments --dataset-path /data/train --output-dir /results/precision --steps 100 --batch-tokens 8192 --seed 42 --common-arg=--depth=4
```

在 CUDA 机器上确认计划后追加 `--execute` 运行。清单 `precision_experiments.json` 中包含四组命令、运行状态和相同格式的指标字段。未执行的实验标记 `NOT_RUN`；没有实际采集到的指标为 `null`。脚本从训练事件与 checkpoint 提取可用的 Loss、BPB、吞吐、显存和 FP8 预检数据。Validation Loss、GPU 利用率、跨实验参数差异、恢复一致性及 FP8 GEMM 加速比需要额外的目标机器测量，缺失时保持 `null`。

单 GPU 的矩阵计算性能对照可运行 `python -m scripts.bench_precision_training`。它包含 FP32、BF16、FP8、FP32-TF32 四种案例，使用相同模型、随机种子和输入；这是合成基准，不能代替完整训练与验证。
