# WSL 复现与证据索引

以下命令在 Ubuntu WSL 执行，工作目录为 /mnt/d/Python/nanochat。审计版本为 10de8eedfe97a5f9ed100b3db52f917f2585705e。使用仓库已有 .venv，不需要 Windows Python。留出 GPU 给一次实验，显式选择一张 CUDA 卡。

~~~bash
cd /mnt/d/Python/nanochat
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
git rev-parse HEAD
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv
.venv/bin/python -c 'import platform, torch, triton; print(platform.platform(), platform.python_version(), torch.__version__, torch.version.cuda, triton.__version__, torch.cuda.device_count())'
mkdir -p outputs/performance_audit
~~~

当前环境为 WSL2 6.18.58.1、Ubuntu glibc 2.39、Python 3.10.20、torch 2.9.1+cu128、Triton 3.5.1、kernels 0.11.7、NCCL 2.27.5。显卡为 RTX 4060 Ti，SM 8.9，显存 16,380 MiB，驱动 621.47。flash-attn 与 FLA 未安装。PATH 中未找到 nsys/ncu。GPU 可用，指定算子缺依赖和多卡不可用分别记录。

## 已运行的仓库测试

~~~bash
.venv/bin/python -m pytest -q -ra \
  tests/test_post_training_optimizations.py \
  tests/test_training_execution_modes.py tests/test_stage_graph.py \
  tests/test_stage_prefetch.py tests/test_gpu_profiles.py tests/test_fa2_train.py \
  tests/test_training_optimization.py tests/test_optimizer_state_regressions.py \
  tests/test_rl_optimizer_regressions.py tests/test_stage_optimizer_sharding.py

NANOCHAT_STAGE_TEST_DEVICE=cuda .venv/bin/python -m pytest -q -ra \
  tests/test_base_four_step_resume.py::test_base_cuda_prefetch_step_timing_does_not_synchronize_whole_device \
  tests/test_sft_trajectory.py::test_bf16_sft_adamw_epsilon_is_checkpointed_and_replayed \
  tests/test_stage_training.py::test_stage_publishes_loadable_checkpoint \
  tests/test_chat_rl_entry_smoke.py tests/test_policy_algorithms.py
~~~

首组 126 passed、4 skipped、1 warning，原始日志为 outputs/performance_audit/required-pytest.log。两个 FA2 用例因 flash_attn 不可导入跳过，一项 opt-in process comparison 跳过，一项等待双卡。

补充组首轮 32 passed、2 failed。失败均来自 default RL 的 RunRecorder 检测到归档期间审计脚本被改写，日志为 outputs/performance_audit/entry-pytest.log。停止审计脚本写入后独立重跑整个 default RL 入口文件，**9 passed**，含两个原失败用例，日志为 outputs/performance_audit/rl-entry-rerun.log。去重后补充组的 34 个用例全部通过。RL 入口测试注入了固定轨迹引擎；RLVR 高级算法恢复用例注入固定 reply 以控制信号，合成生成基准使用真实 GPU 采样实现。

审计工具的独立回归用例 tests/test_perf_audit_trace_summary.py 已通过，验证并行 H2D/kernel 区间重叠、CPU 发射区间的关联和 Kineto GPU 镜像标记的去重。

## 可重复 A/B 和 GPU attribution

~~~bash
export TORCH_LOGS=recompiles
.venv/bin/python -m scripts.performance_audit.benchmark \
  --cases base:dense base:fused base:fa2 base:graph base:fp8 \
    sft:dense sft:sparse sft:inductor sft:packed sft:packed-fa2 \
    rl rlvr dpo cpt distill \
  --steps 50 --repeats 3 --warmup 10 --profile-steps 2 \
  --trace-dir outputs/performance_audit/repro-stage-traces \
  --out outputs/performance_audit/repro-stage.json

.venv/bin/python -m scripts.performance_audit.benchmark \
  --cases base:dense base:sdpa-flash base:sdpa-auto sft:packed sft:packed-auto sft:packed-efficient \
  --trace-dir outputs/performance_audit/repro-sdpa-traces \
  --out outputs/performance_audit/repro-attention.json

.venv/bin/python -m scripts.performance_audit.benchmark \
  --cases rl-rollout rlvr-rollout \
  --trace-dir outputs/performance_audit/repro-rollout-traces \
  --out outputs/performance_audit/repro-rollout.json

.venv/bin/python -m scripts.profile_stage_prefetch \
  > outputs/performance_audit/repro-prefetch.json
~~~

已提交到审计目录的 JSON 为以上对照的结果。初始运行默认也试了 3 条 rollout，发现 synthetic fixture 长度多一个 token，修正后的完整 4 条在 ROLLOUT_RESULTS.json。DPO cache 使用重复 pair，初始化 miss 后记录热命中结果。训练基准记录第一次 loss、首步梯度/参数比较（有效的等目标变体），以及 setup、first step、余下预热和稳态。图模式 A/B 包含优化器自己的 compile 计数；另外记录 Dynamo recompile 日志。冷编译对照需每个变体在独立进程和独立 TORCHINDUCTOR_CACHE_DIR 中运行。此处重复的是各条件 3 个稳态窗口，同一变体的训练状态在 3 个窗口间连续推进。

原始 trace 在 outputs/performance_audit/cross-stage-traces 和 sdpa-traces 下。沿用仓库的 outputs 忽略规则，不提交这些大文件。按 trace 生成 CUDA 时间线、拷贝、同步与 kernel TOP20。

~~~bash
.venv/bin/python -m scripts.performance_audit.trace_summary \
  outputs/performance_audit/cross-stage-traces/base-graph.json
~~~

## 原生入口 profiling

正式 BASE/SFT 有 --train-profile-dir 和 --train-profile-steps，也可用 --profile-compile。scripts/optimization_profile.py 解析真实训练事件；scripts/bench_gpu_ablation.py、scripts/bench_runtime_compile.py、scripts/bench_train_segments.py、scripts/bench_attention_training_audit.py 是模型、段耗时或注意力对照，覆盖范围小于完整生产训练生命周期。预取微基准已实际运行，并用统一的阶段组件基准重复测量。

小型原生 DPO/RLVR trace 使用仓库的 toy tokenizer 和写入磁盘的真实 checkpoint。RLVR fixture 通过初始化输出层使数值验证有有效信号，实际运行原生随机生成和 verifier。命令中的目录须尚未存在。

原生实测均完成 8 次更新和 2 步 profile，并发布 step 8 checkpoint。trace 保存在 outputs/performance_audit/native-profile-02，机器摘要为 [NATIVE_RESULTS.json](NATIVE_RESULTS.json)。初版 wrapper 错把 optimizer 模块作为 torch.optim 属性，导入异常。改用显式 import 后已在两条入口复验。

尾部 DPO 轨迹用 --skip 6 --steps 3，训练保持 --steps 8，输出改用新的 dpo-terminal-run 目录。此时 profiler 在程序退出时导出未跨满三个 optimizer 边界的窗口，设计上包含最后的 validation 和 checkpoint。它不进入稳态吞吐表。

~~~bash
export PYTHONPATH=tests:.
audit_run=outputs/performance_audit/repro-native
.venv/bin/python -m scripts.performance_audit.native_fixture "$audit_run"

.venv/bin/python -m scripts.performance_audit.profile_entry \
  --eager-regions --skip 4 --steps 2 --out "$audit_run/dpo-trace.json" \
  scripts.chat_dpo --source-dir "$audit_run/source" --source-step 0 \
  --output-dir "$audit_run/dpo" --train "$audit_run/dpo-train.jsonl" \
  --validation "$audit_run/dpo-validation.jsonl" --steps 8 --device cuda \
  --compute-dtype bfloat16 --execution-mode eager --batch-preference-pairs

.venv/bin/python -m scripts.performance_audit.profile_entry \
  --eager-regions --skip 4 --steps 2 --out "$audit_run/rlvr-trace.json" \
  scripts.rlvr_train --source-dir "$audit_run/source" --source-step 0 \
  --output-dir "$audit_run/rlvr" --train "$audit_run/rlvr-train.jsonl" \
  --validation "$audit_run/rlvr-validation.jsonl" --steps 8 --device cuda \
  --compute-dtype bfloat16 --execution-mode eager --group-size 16 \
  --verifier numeric_last --reply-budget 2 --rlvr-active-only
~~~

对真实任务，将 module 和 module 后的参数换为计划实际启动的原生入口及本地数据、tokenizer、父 checkpoint。保留 stage 注册身份、评估、保存周期和恢复参数。可用原生 trainer events 与同一个窗口边界得到真实无 profiler 吞吐。profile_entry 通过 optimizer update 后的边界前进，跳过无学习信号尝试的情况需要从原生日志单独计入。eager 区域标记可能改变 CPU 测量，编译组保持无运行包装；用 profiler 归因，用未打开 profiler 的运行测吞吐。

真实多卡需至少两张 GPU、存储可访问且经校验的正式数据/权重。通过 torchrun 单独运行各入口，按每 rank 导出 trace，比较 NCCL 事件区间而非跨流直接相加。记录实际 rank batch/padding、有效 token、通信/计算交集、尾 rank、state shards 与恢复行为。确认记录策略版本、环境变量、各阶段算子命中和失败原因。
