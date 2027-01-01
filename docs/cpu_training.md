# Nanochat CPU 训练

在 Linux 或 WSL 的项目目录中使用项目 Python 环境。BASE 和 SFT 沿用原入口、数据格式、优化器和检查点。CPU Profile 需要显式启用。已有直接调用可继续使用原配置。

```bash
python -m scripts.run_training cpu base --threads 3 -- \
  --compute-dtype=float32 --model-tag=cpu-base \
  --dataset-path="$BASE_DATA" --tokenizer-dir="$TOKENIZER" \
  --depth=2 --aspect-ratio=64 --head-dim=64 --attention=mha \
  --max-seq-len=128 --device-batch-size=2 --total-batch-size=512 \
  --num-iterations=100 --eval-every=25 --eval-tokens=1024 \
  --save-every=50 --core-metric-every=-1 --sample-every=-1

python -m scripts.run_training cpu sft --threads 3 -- \
  --compute-dtype=float32 --model-tag=cpu-base --model-step=100 \
  --sft-dataset-path="$SFT_DATA" --load-optimizer=0 \
  --max-seq-len=128 --device-batch-size=2 --total-batch-size=512 \
  --num-iterations=16 --eval-every=8 --eval-tokens=1024 \
  --save-every=8 --chatcore-every=-1
```

启动 CLI在导入 PyTorch 前设置 OpenMP、MKL、OpenBLAS 和 Rayon，并隔离 CUDA。也可直接执行 `python -m scripts.base_train --device-type=cpu --cpu-profile=auto ...` 或对应 SFT 入口。

| 选项 | 行为 |
| --- | --- |
| `--cpu-profile=reference` | 默认单线程、eager 和参考 SDPA |
| `--cpu-profile=auto` | 默认单线程和参考 SDPA，按可见拓扑设置进程亲和性，精度 auto 选择 FP32 |
| `--cpu-profile=optimized` | 使用可见物理核心数、affinity 和 cgroup 配额计算候选线程数，可显式指定 |
| `--cpu-threads=N --cpu-interop-threads=N` | 每 rank 的 PyTorch 线程数，接受 cgroup 和 affinity 校验 |
| `--cpu-numa=auto\|off` | 依据可见 CPU 拓扑分配亲和性，或由调用方管理亲和性 |
| `--numa-node N` | 依赖系统 `numactl`，同时绑定单个 NUMA 节点的 CPU 和内存 |
| `--cpu-compile=inductor` | 显式运行静态形状候选，eager 是 CPU Profile 默认值 |
| `--cpu-attention=grouped` | 显式评测分组 K/V 展开路径，参考 SDPA 是默认值 |
| `--compute-dtype=bfloat16` | 显式硬件及算子前检，Dense 训练保留 FP32 主权重和优化器状态，embedding 用 C |
| `--cpu-attention=native-bf16` | 额外校验 BF16 CPU Flash SDPA 前向、反向和三类掩码 |
| `--cpu-memory-mib=N` | 每 rank 峰值 RSS 预算，前检模型和微批下界，更新前检查实际 RSS |
| `--ranks N` | 单机 torchrun 和 Gloo，默认 1，沿用仓库的梯度归约与分片优化器 |

AMP 和显式权重转换采用现有模型的显式计算 dtype。严格 FP32 将可用的 oneDNN FP32 matmul 精度设为 IEEE。CPU BF16 的默认注意力继续使用原有 FP32 提升路径。训练在启动时决定精度。

保持全局 batch 时，`total-batch-size` 应能被 `max-seq-len * device-batch-size * world_size` 整除。改动微批和 rank 数前创建独立实验。恢复时使用原命令的 CPU Profile、线程、后端、编译设置和 world size。BASE 追加 `--resume-from-step=N` 并移除 `--tokenizer-dir`，SFT 追加 `--resume-step=N`。BASE 使用检查点绑定的 Tokenizer。CPU Profile 和原有训练策略会一并写入检查点。

RSS 检查是主训练进程的高水位采样和预计下界。操作系统或 cgroup 可以先于采样拒绝大额分配，worker 的 RSS 也由各自进程记账。预取沿用独立的 Linux 内存预算机制。CPU 路径的预取保持 CPU 张量，已有 CUDA 传输由设备分支处理。

## 探测与基准

```bash
ONEDNN_VERBOSE=1 python -m scripts.cpu_profile \
  --threads 1 --length 8 128 1024 --output cpu-profile.json \
  >onednn-and-profiler.log 2>&1

python -m scripts.cpu_bench --dataset "$BASE_DATA" --tokenizer "$TOKENIZER" \
  --original-source "$BEFORE_CHECKOUT" --output "$BENCH_DIR" \
  --steps 16 --warmup 5 --repeats 3

python -m scripts.verify_text_training --device-type=cpu --mode=all
```

Profiler 记录实际的前向和反向运算、相对 FP64 的误差以及矩阵乘法能力。CPU 标志只能解释候选资格。确认 BF16 加速需要保留真实内核及 oneDNN 日志。多 NUMA 服务器应同时记录内存节点和 CPU 归属。

基准使用真实语料生成固定、带文档边界的 batch 序列。相同权重、输入、监督位置和 LR 策略用于计算消融。B10 另报同一流的数据等待和内容哈希。B11 报两个 rank 的合计 CPU 时间与各进程 RSS 高水位之和。默认 Inductor 允许复用磁盘缓存并保留初次更新耗时，`--cold-compile` 为每次试验创建独立缓存。详细口径见实际验收证据。

| 平台 | 可执行路径 | 当前本机硬件验证范围 |
| --- | --- | --- |
| x86-64 AVX2 | FP32、SDPA、eager、可选 Inductor | WSL 单 NUMA |
| x86-64 AVX512-BF16 或 AMX-BF16 | 按硬件、oneDNN 和算子前检选择 BF16 候选 | 需对应 CPU |
| ARM BF16 | 按 ISA、PyTorch 构建及算子前检评估 | 需对应 CPU 和构建 |
| 多 Socket 或 NUMA | 系统 NUMA 绑定和单机 Gloo 候选 | 需多节点主机实测 |
| NVIDIA CUDA | 原训练入口和 GPU Profile | RTX 4060 Ti 本机回归，A800 单独验收 |

线程设置和 NUMA 的参考来自 PyTorch 文档。CPU Flash SDPA 的可用性以当前 PyTorch 的实测内核为准。 [PyTorch Performance Tuning Guide](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html) · [PyTorch CPU SDPA](https://pytorch.org/blog/new-features-for-ai/)
