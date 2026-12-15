# 云端回归结果

环境为 Linux、Python 3.11.12、PyTorch 2.9.1+cu128、CUDA 12.8、pytest 8.4.2、PyArrow 26.0.1，单张 RTX 5060 Ti。隔离虚拟环境继承云端 CUDA/PyTorch，其他依赖按项目约束安装，未按 `uv.lock` 重建整个环境。基线为 `b7ceb4792cbb065b1d8690565f175d7ac3ee65b4`。最终快照是该基线加审计补丁，源码和补丁哈希见 [metrics.json](metrics.json)。

| 范围 | 通过 | 失败 | 跳过 | 耗时 |
| --- | ---: | ---: | ---: | ---: |
| 修前完整非 slow 回归 | 1,036 | 0 | 37 | 275.31 s |
| 最终完整非 slow 回归 | **1,045** | **0** | **37** | **266.73 s** |
| 分层 · 基础 | 152 | 0 | 0 | 见 JUnit |
| 分层 · 模型和推理 | 191 | 0 | 32 | 见 JUnit |
| 分层 · Base 和优化器 | 63 | 0 | 0 | 见 JUnit |
| 分层 · SFT（含 opt-in 恢复） | 43 | 0 | 0 | 见 JUnit |
| 分层 · Checkpoint | 51 | 0 | 0 | 见 JUnit |
| 分层 · 数据 | 87 | 0 | 1 | 见 JUnit |
| 四个缺陷的定向回归和旧审计用例 | 185 | 0 | 0 | 44.08 s |
| 精度矩阵及精度策略 | 18 | 0 | 0 | 123.72 s |
| campaign、RL、读表专项 | 30 | 0 | 0 | 43.70 s |

基线收集 1,073 项，最终收集 1,082 项。分层、定向用例与完整回归重叠。最终完整回归的 37 项跳过包括 33 项 FA2/FA3 或设备精度条件及 4 项 opt-in。4 项 opt-in 已通过独立分层或专项运行。分层数据中被跳过的 `xlwt` 用例安装可选依赖后已在专项和最终完整回归通过。最终完整套件有一条警告，详情留在原始 stdout。

```bash
export PYTHONPATH="$PWD/data:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export UV_PROJECT_ENVIRONMENT=/hy-tmp/nanochat-audit-20261215-b7ceb47/venv-fast
"$UV_PROJECT_ENVIRONMENT/bin/python" -m pytest \
  tests data/tests data/data_auditor/tests -m 'not slow' -q -ra
```

首次云端回归没有设置 `UV_PROJECT_ENVIRONMENT`，两个 `runs/acceptance.sh --cpu` 子进程找不到默认的 `.venv/bin/python`。在基线和最终快照设置实际环境后，同一套件均通过。旧审计的 `test_audit.py` 单独执行，避免与数据审计中的同名测试在同次收集时冲突。slow 标记的收集和 opt-in 执行记录在云端 `evidence-v2`。

JUnit、运行环境、收集日志、失败首轮及重跑记录均保留在 `/hy-tmp/nanochat-audit-20261215-b7ceb47` 的 `evidence` 和 `evidence-v2`。机器可读统计和跳过原因见 [metrics.json](metrics.json)。
