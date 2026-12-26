# DSA 单卡离线实验

本目录用于开发和数值验证。两个实验后端都没有通过正式训练验收。不要用它们恢复原生后端的检查点。A100 和 A800 当前状态均为 `PENDING_SM80_VALIDATION`。

## 在预装依赖的 Linux 环境运行

使用一个可见的 CUDA 设备，在仓库根目录或离线包解压目录执行。包内提供 `SOURCE.SHA256`、`sm89-dependencies.json` 和项目锁文件。依赖记录的摘要对应安装目录中的元数据和文件清单。程序不会安装依赖。离线包不含驱动、wheel、训练数据或权重。建议使用 Python 3.12、CUDA 版 PyTorch 2.9.1、Triton 3.5.1、pytest、NumPy、PyArrow 和项目运行依赖。设备工具需有 `nvidia-smi`。首次运行会在本地编译 Triton 内核。

```bash
CUDA_VISIBLE_DEVICES=0 bash runs/local_training_offline.sh a800 /tmp/a800-smoke --smoke
CUDA_VISIBLE_DEVICES=0 bash runs/local_training_offline.sh a800 /tmp/a800-full
CUDA_VISIBLE_DEVICES=0 bash runs/local_training_offline.sh a100 /tmp/a100-full
CUDA_VISIBLE_DEVICES=0 bash runs/local_training_offline.sh 4060 /tmp/ada-smoke --smoke
```

每次提供全新的输出目录。先按实际设备选择其中一条命令。设备名称、计算能力或包内校验和不符会中止。短测包含定向测试、两层数值轨迹以及 D32 单层训练。完整流程增加六层数值轨迹、独立搜索和训练初筛。检查 `tests.xml`、`numeric.jsonl`、`fork-small.jsonl`、`summary.json` 及 `tuning/`。退出码 0 只表示程序跑完，不能据此放行数值一致性或性能。不得把 SM89 的调优记录用于 SM80。

## 在完整仓库单独复现

合成训练默认每轮预热 20 步、计时 30 步、独立初始化 3 次。同轮各模式使用相同种子和批次，反转相邻轮的顺序。输入为固定随机序列，吞吐用于检查算子开销。每步监督数是排除文档跨界后的预测目标数。数据和模型质量另用真实 BASE 检验。

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m experiments.local_training.train --length 2048 --batch 2 --mode native compact indexed --out medium.jsonl
python -m experiments.local_training.train --model small --length 2048 --batch 1 --mode native compact indexed --out small.jsonl
python -m experiments.local_training.train --model hybrid --length 1024 --batch 1 --mode native indexed --out hybrid.jsonl
python -m experiments.local_training.train --length 4096 --batch 2 --mode native indexed --out long.jsonl
python -m experiments.local_training.numeric --out numeric.jsonl
python -m experiments.local_training.tune --cache tuning
python -m experiments.local_training.operators dense --out dense.jsonl
python -m experiments.local_training.operators recurrent --out recurrent.jsonl
python -m experiments.local_training.operators fused --out fused.jsonl
python -m experiments.local_training.flex --out flex.json
python -m experiments.local_training.packing outputs/lccc_dsa_base_ab/audit_2026 --out packing.json
```

可选算子需有对应的 flash-attn、fla-core、liger-kernel 或 cut-cross-entropy。结果中的 `MEASURED` 仅表示获得数据，`BLOCKED` 需要读错误原因。选择器搜索只写入本设备的候选结果。默认不载入搜索结果。模型的重计算、SwiGLU 与 AdamW 模式只影响此次合成实验。AdamW 单独与其融合版本配对，不与 Muon 视为同一优化器。

## BASE 开关与回退

在普通单卡 CUDA BF16 DSA 实验中指定 `--attention dsa --attention-backend sdpa --cuda-graph off`，并使用固定序列长度。保留数据和种子，分别在新的模型目录使用以下参数。

| 参数 | 含义 |
|---|---|
| `--full-sequence-backend torch` | 仓库已有的整段策略，超限分块。作为对照或回退。 |
| `--full-sequence-backend experimental-compact` | 只保留选中位置的索引点积用于反向。要求在整段 Triton 选择器预算内。 |
| `--full-sequence-backend experimental-indexed` | 按 Query 分块打分，直接读取选中的 MHA K/V。反向使用 FP32 原子累加。 |

不启用实验时按原有默认参数启动即可。禁止把实验结果当作正式训练检查点。已有检查点的续训必须沿用原策略。切换策略时从相同初始条件启动独立实验。严格重放、分布式、FP8、图捕获和共享索引不在这两个开关的适用范围。

`python -m experiments.local_training.phases NEW.jsonl <BASE 参数>` 仅用于完整仓库的单独显存探针。它会同步设备并在每个阶段重置峰值，应读取 JSONL 的逐阶段数据。吞吐使用无探针的 BASE 进程。用 `python -m experiments.local_training.trace_summary PROFILE_DIR/rank0` 读取已有的训练追踪。需要 ijson。时间按 CUDA 操作的 External id 映射到 CPU 发射阶段，主机时间和内核时间可能重叠。
