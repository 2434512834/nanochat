# 云端最小复现与对照

环境为 Linux、Python 3.11.12、PyTorch 2.9.1+cu128、CUDA 12.8、RTX 5060 Ti。前三项在 CPU 和 CUDA 上执行，显存分项在 CUDA 上执行。使用两份独立源码快照。

在云端审计目录 `/hy-tmp/nanochat-audit-20261215-b7ceb47` 下，进入 `baseline-lf` 或 `final-v2` 后执行同一探针。

```bash
PYTHONPATH="$PWD/data:$PWD" OMP_NUM_THREADS=1 TORCHDYNAMO_DISABLE=1 \
  ../venv-fast/bin/python ../probes.py
```

| 编号 | 最小输入 | 修复前实际 | 修复后实际 |
| --- | --- | --- | --- |
| BUG-001 | 两个标量参数均为 1，梯度均为 1，两个 AdamW 组的 LR 分别为 `0.01` 和 `1e100` | `RuntimeError`。第一个参数变为 `0.9900000095367432`，第二个参数仍为 1，两个状态步数均为 1。 | `ValueError` 明确定位第 1 号组，两个参数仍为 1，优化器状态为空。 |
| BUG-002 | 转置的 2×3 目标，含一个 `-1`，每个损失为 1，评分合计 5 个目标、7 字节 | `RuntimeError` 提示 stride 与 `view` 不兼容。 | BPB 为 `1.030496457777831`，与 `5/(7*ln(2))` 一致。 |
| BUG-003 | logits 为 `[3e38, -3e38, -inf]`，全词表，温度 `3e38` | `[1.0, 0.0, 0.0]` | `[0.8807970783627018, 0.11920292163729818, 0.0]`，与 FP64 参考一致。 |
| BUG-004 | CUDA 上的 `Linear(4,4)`、一次 backward 和 AdamW step，比较 `cuda` 与当前编号设备。 | `cuda` 记录 0 / 0 / 0 字节，带编号设备记录 80 / 80 / 160 字节。 | 两种名称均记录 80 / 80 / 160 字节，allocator 总量一致。 |

BUG-004 的最小命令在云端 `final-v2.sh`，回归入口为 `python -m pytest tests/test_hardware_metrics.py -q`。

保留了修前、修后输出，以及每个缺陷的 pytest 回归。优化器还用两进程 Gloo 验证仅一个 rank 收到极端 LR 时所有 rank 在更新前失败。
