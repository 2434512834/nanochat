# 训练入口与迁移指南

在 Linux 或 WSL 的仓库根目录运行 `uv sync --locked --extra gpu`，安装 CUDA 12.8 版 PyTorch。启动脚本默认使用 `.venv/bin/python`，可用 `NANOCHAT_TRAIN_PYTHON` 指定已有依赖的 Linux Python。RTX 5090 使用支持 Blackwell 的 NVIDIA 驱动。

| 入口 | 用途 |
| --- | --- |
| `runs/a100.sh` | A100 系列 |
| `runs/a800.sh` | A800 系列 |
| `runs/consumer.sh` | RTX 3090、4090、4060、4060 Ti、5090 等消费级显卡 |

三个入口共用 `scripts/run_training.py`。`runs/` 只放硬件启动器，训练配方和资源预检参数分别放在 `configs/training/` 和 `configs/training/resources/`。共享 SM80 配方由 A100、A800 的资源预检使用，两者各自覆盖设备类型和预算。语料与评估输入分别放在 `data/` 和 `eval/fixtures/`。运行结果可放在 Git 忽略的 `outputs/`。

在 CPU 上使用 `python -m nanochat train cpu base --threads 4 -- TRAINER_FLAGS`。H100 使用 `python -m nanochat train gpu h100 base -- TRAINER_FLAGS`，其他 CUDA 设备可用 `gpu auto`。GPU `--dry-run` 会打印设备、实际传给训练器的命令和解析参数。Checkpoint 元数据记录训练器确认的有效参数及来源。

```bash
bash runs/consumer.sh check
bash runs/consumer.sh base --dry-run -- \
  --dataset-path /data/lccc_base --tokenizer-dir /data/tokenizer \
  --depth=6 --max-seq-len=512 --num-iterations=100
CUDA_VISIBLE_DEVICES=0,1 bash runs/a100.sh base --gpus 2 --accumulation-steps 8 -- \
  --dataset-path /data/lccc_base --tokenizer-dir /data/tokenizer --num-iterations=100
bash runs/a800.sh sft -- --model-tag=my-model --resume
bash runs/consumer.sh base -- --help
```

`--` 前是启动参数，后面是训练器参数。上例的 `--dataset-path` 指向转换后的数据集根目录，`--tokenizer-dir` 指向已训练的分词器。`check` 输出 GPU 型号、显存、计算能力和原生 BF16 支持。`--dry-run` 探测可见 GPU，打印训练命令。`--gpus N` 从可见设备中选用前 N 张，多卡训练使用 `torch.distributed.run`。多节点和并行拓扑使用 `python -m scripts.distributed_train --parallel-config FILE -- …`。

新启动的 BASE 和 SFT 根据所选 GPU 的最小显存、上下文和显式全局 batch 估算每卡 microbatch。所有选中卡都支持原生 BF16 时默认用 BF16，否则用 FP32。用 `--device-batch-size`、`--total-batch-size`、`--compute-dtype` 覆盖。BASE 默认累积 4 个 microbatch。显式指定上下文的 SFT 默认累积 1 个，继承上下文时由 SFT 训练器计算全局 batch。`--accumulation-steps` 与 `--total-batch-size` 二选一，SFT 用前者时须通过 `--max-seq-len` 或 `--data-profile` 指定上下文。实际显存占用还取决于模型规模和注意力后端。

在原 `NANOCHAT_BASE_DIR` 下传入原模型标签和 `--resume` 可恢复训练。BASE 用 `--resume-from-step`、SFT 用 `--resume-step` 指定检查点。训练器读取检查点保存的 batch、精度及运行身份。

## 迁移映射

以下 Python 命令使用项目虚拟环境。历史实验说明中的运行结果路径指向本地生成的产物。

| 旧脚本组 | 当前调用 |
| --- | --- |
| A100/A800 共用启动器、Ampere BASE | 硬件脚本的 `base`、`sft`、`curriculum` 和 `bench` 子命令。数据预检可单独用 `python -m scripts.base_preflight_launch`，分布式 BASE 可用 `python -m scripts.distributed_train` |
| 3090、4060 全课程启动器 | `bash runs/consumer.sh curriculum -- --plan --no-teacher`。3090 配方加 `--gpu-model=3090`。消融用 `curriculum -- ablation SPEC --output DIR --estimate`。正式课程用单卡 |
| 4060 Dense Campaign、A800 限时 Dense | 选择对应硬件入口并传入 `dense -- --dataset PARQUET --run-dir RUN --base-steps N --sft-steps N`。默认配方为 `configs/training/4060.yaml`，其他配方通过 `--config FILE` 指定。数据转换使用 `--preserve-turns --session-isolation`。预算使用 `--gpu-budget-hours`、`--reserve-seconds`、`--expected-step-seconds`。正式质量提供 `--suite`、`--quality-policy` 和 `--split-audit`。当前 Campaign 用 `--resume`。旧 Campaign 可用原检查点和训练参数从 BASE 或 SFT 恢复 |
| 4060 Ti Dense 验收 | 按 `configs/training/4060ti_dense.yaml` 设置语料路径，再运行 `python -m scripts.accept_4060ti_dense --root RUN` |
| MiniMind 分阶段训练、64M 入口、Zero 实验辅助脚本 | `python -m scripts.minimind_train all RAW WORK zero`，或 `full`。支持 `--resume`、`--prepare-only`、`--evaluate`、`--prepare-rlaif`。原云端 Zero 实验分别用 `python -m experiments.nanochat_64m_zero_v1.audit WORK` 和 `python -m experiments.nanochat_64m_zero_v1.run WORK` 审计与执行。单阶段用 `python -m scripts.minimind_train base WORK`，也支持 `sft`、`sft-second` |
| CPU 与 RL 启动器 | `python -m scripts.run_training cpu base --ranks 2 --threads 4 -- TRAINER_FLAGS`，也支持 `sft` 和 `--numa-node`。RL 用 GPU 脚本的 `rl` 模式或 `python -m scripts.chat_rl --require-explicit-source` |
| H100 Speedrun、Miniseries、Scaling Laws | BASE 用 `python -m scripts.distributed_train` 或 `torchrun -m scripts.base_train`；FP8 用 `python -m scripts.fp8_preflight` 预检；网格用 `python -m scripts.scaling_law`，完成记录用 `python -m scripts.training_result`。评估用 `eval.base_eval` 和 `eval.chat_eval` |
| Advanced LLM、算术、原生蒸馏 | `python -m advanced_llm.experiment`、`python -m experiments.arithmetic`、`python -m scripts.distill_train` |
| 量化 Phase 161 | `python -m scripts.quant_rank_probe`、`scripts.quant_scheduler_check`、`scripts.quant_resume`，以及 `pytest tests/test_quantization_native.py tests/test_quantization_runtime.py tests/test_continuous_batch.py tests/test_mx_format.py` |
| CPU、离线和 Frontier 回归 | `python -m scripts.run_training regression cpu`，或 `frontier`、`smoke`。用 `--` 传 pytest 参数，用 `--report-dir DIR` 保存测试日志和 JSON 结果。单卡 Frontier 重放用 `python tests/frontier_replay.py --device cuda --steps 4 --dsa torch --out OUT` |
| 生命周期和单卡验收 | `python -m scripts.lifecycle_smoke WORK`、`python -m scripts.final_single_gpu_acceptance --work WORK --stage STAGE`。后者支持证据验证和继续运行。Dense 验收由 `scripts.dense_campaign` 调用 `scripts.campaign` 核对 |
| 数据隔离、LCCC 和 Run5 Wiki 历史复现 | 准备用 `scripts.prepare_lccc_isolation`、`scripts.prepare_run5_wiki` 和 `data.cli`；审计用 `nanochat.lifecycle_isolation`、`scripts.pretraining_audit`、`scripts.data_isolation_evidence`；缓存、过拟合和恢复用 `scripts.accept_lccc_base_cache`、`scripts.accept_lccc_overfit`、`scripts.accept_lccc_resume` 和 `scripts.accept_run5_inference` |
| 基准脚本和成对比较 | `python -m scripts.bench_cpu_queue`、`scripts.bench_lccc_pipeline`、`scripts.bench_precision_training`、`scripts.cpu_bench`；GDN/Muon 用 `scripts.base_train` 的原生优化器参数；LCCC 汇总用 `scripts.summarize_lccc_pipeline` |
