# A100 和 A800 共用训练入口

实测和限制见 [A800 验收报告](../../实验报告/训练性能与显存/A800_VALIDATION_REPORT.md)。本轮只验收单卡 BASE 的部分路径。正式多阶段训练沿用既有质量门禁。联合候选已撤销，禁止根据短测数值改写正式配置。

## 启动与数据

在 Linux 或 WSL Linux 的项目根目录使用已有的 .venv。云端测试副本位于 /hy-tmp/nanochat-a800，.venv 链接到 /hy-tmp/nanochat/.venv。所有入口设为离线，训练中不安装依赖。旧的 A100.sh、A800.sh 已移除。

```bash
source .venv/bin/activate
export NANOCHAT_BASE_DIR=/hy-tmp/lccc-bpe
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=4
export TORCHINDUCTOR_CACHE_DIR=/hy-tmp/inductor
# 无 .git 的上传快照使用原提交号，另外对实际 Python 源码逐文件取哈希
export NANOCHAT_SOURCE_COMMIT=2771ac156d5a7d8de09b9da28bcf20c1e6e1974d
bash runs/ampere.sh a800 --check-gpu
bash runs/ampere.sh a800 --plan --no-teacher
bash runs/ampere.sh a100 --plan --no-teacher
```

诊断默认使用 /hy-tmp/datasets/LCCC-Base/parquet/lccc_base 和 /hy-tmp/lccc-bpe/tokenizer。可通过 --data 和 --tokenizer 分别替换。需要包含 train、val、test 分片的 manifest，检查跨集精确重复及文件清单。测试集只参与身份校验。GPU 型号、SM 或 BF16 支持不符即失败。单卡取 CUDA_VISIBLE_DEVICES 中的第一张，分布式 BASE 使用 --distributed-base 转发给 ampere_base.sh。

正式流程的 --check、--run、ablation、evidence 继续走 scripts.launch_text。--check-gpu 只做诊断前置检查。--run 使用正式训练目录、教师与各阶段数据约束，单独一份 LCCC-Base 无法替代全部阶段。以下仅列正式入口，先核对 --plan 和 --check 的输出。

```bash
bash runs/ampere.sh a800 --check --no-teacher
bash runs/ampere.sh a800 --run --no-teacher
```

## 复测

每个诊断命令独立生成 outputs/a800_optimization 下的新目录。也可以传 --output 指定一个不存在的目录。--scratch 选择临时 checkpoint 的存放位置，先核对空间和主机内存。每个进程结束后清理临时权重，保留命令、逐步统计、验证结果和日志。诊断命令不产出长期训练用权重。

```bash
gpu=(bash runs/ampere.sh a800)
tmp=(--scratch /dev/shm)
small=(--backbone gqa-4 --depth 8 --length 1024 --batch 2 --tokens 2048)
"${gpu[@]}" --capacity --depths 34 40 --case baseline "${tmp[@]}"
"${gpu[@]}" --capacity --depths 32 36 38 40 41 42 44 48 --case ce "${tmp[@]}"
"${gpu[@]}" --capacity --depths 40 42 43 44 --case ce --muon-chunk 4 "${tmp[@]}"
"${gpu[@]}" --verify --case ce --deterministic "${tmp[@]}"
"${gpu[@]}" --benchmark "${small[@]}" --case ce --warmup 5 --steps 20 --repeats 1 "${tmp[@]}"
"${gpu[@]}" --profile "${small[@]}" --case ce --warmup 5 --steps 6 "${tmp[@]}"
"${gpu[@]}" --autotune --case baseline --backbone gqa-4 --depth 8 --tokens 8192 \
  --lengths 1024 --batches 1 2 4 8 --warmup 10 --steps 30 "${tmp[@]}"
```

- --verify 默认小模型 D8、gqa-4、长度 1024、微批 1、更新预算 2048。其余模式默认 D32、DSA、长度 2048、微批 1。单步数值探针使用真实首批，主动给零初始化的输出投影非零权重，检查梯度传播。真实 BASE 续训沿用正常初始化。对比每步梯度与权重 SHA256，同一检查点内按清单核对文件哈希，跨独立运行比较张量及状态。运行 ID 会使序列化文件字节不同。
- --case baseline 用 eager BF16 和 SDPA。--case ce 只切换融合交叉熵。compile、graph、projection、norm、whole 只用于诊断。--backend fa2 需要已安装的兼容扩展。独立文档 DSA 拒绝图捕获。--muon-chunk 仅限两步容量探针。编译或图请求未观测到编译或回放、监督为空、更新探针异常会失败。--capacity 和 --autotune 允许子进程 OOM 并记录，其他错误立即中止。所有候选都超出显存线时返回非零，仍可检查 results.json。
- --benchmark 默认 100 步预热、100 步计时、10 对交替次序。计时窗口的有效吞吐等于监督目标总数除以步耗时总和。--autotune 仅搜索可整除的批次，默认保留 10% 总显存，按各独立进程有效吞吐中位数排序，拒绝全部运行中任一次 CV 超过 3% 或跨进程 CV 超过 3% 的候选。缺少合格配置返回 null。单次结果只能用于初筛。
- 单项验收通过再考虑完整 A/B 和 --stability-test。后者会依次从头运行 100、1000、5000、10000 步，需单独安排租用时间。性能和剖析独立运行，--profile 输出 trace.json、operators.txt 和 summary.json。统计文件使用 metrics.csv 和 results.json，避免在多个 CSV 中重复保存。nvidia-smi 采样独立执行。
- 只有同时满足数学、续训、稳定性与性能要求的配置才可考虑进入正式计划。没有把自动搜索结果写回正式训练或修改已有 checkpoint。
