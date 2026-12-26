# 训练与评测回归用例索引

后续问题索引见 [TEXT · 曾经出现过问题](../docs/审计/TEXT.md)，包含数值、数据隔离、恢复、研究工具与 23 项能力的复查入口。

2026-12-25，main 基准 `ce3656fa8eedbbd4c56006c91279eadbd35d64ea`。本轮只改测试。保留工作区已有的 Muon、DSA、索引器及其他未提交修改。测试使用既有实验模块和测试夹具，需保留 `experiments/facts_ablation.py` 和 `experiments/facts_evidence.py`。

## 要防止的问题

|风险及入口|测试文件|判定依据|
|---|---|---|
|P0 题目生成 → 发布 → 评测|test_published_data_regressions.py、test_facts_review.py|两个种子用原 U/V/Z 规则读取真实发布的 dev 题集，另从三分区重建事实，核对主体、位置、干扰项、缺失与反事实|
|P0 MID 去重 → 完整分组 → 文件复用|test_published_data_regressions.py、test_facts_review.py|验证集先去重，训练保留 128 篇，验证保留 64 篇。按原顺序逐篇检查落盘，拒绝复用或覆盖残缺文件|
|P0 DSA 选择 → 复制监督 → 优化器|test_copy_regressions.py、test_learning_audit.py|8 字插值和 13 字外推不得进训练，检查中英文混批、提示和 padding 掩码、首字符和 EOS。分别检查完整保留、短序列分数剪枝、长序列 Top-K 对索引梯度、参数和二阶矩的影响|
|P0 BASE → Muon → 跨进程恢复|test_gpu_four_replay.py、test_base_four_step_resume.py|验证第 2 步实际停训和非空更新。普通编译模式额外比较四段张量摘要，覆盖第 3 步宽投影。原始 MHA、DSA 仍在关闭追踪时单独比对梯度、优化器、模型、数据与 RNG|
|P0 奖励头拟合、选择与晋级隔离|test_lifecycle_regressions.py|直接 reward_train 入口的四种类型及自动拟合的两种类型，要求措辞变体和语义簇泄漏在模型加载前被拒绝，允许合法的否定或大小写区别|
|P1 固定抽样、监督、回放和来源|test_lifecycle_regressions.py、test_lifecycle_budget.py|整数配额、实际监督份额、重复上限、重建和续训。回放不能补足主数据的 token 或文档预算。目录中存在父快照不足以证明继承关系|
|P1 零奖励差异|test_group_advantages.py|GRPO、center、RLOO 均走 RLVR 入口，平坦奖励必须拒绝，不能调用 AdamW.step 或发布权重|
|运行环境|test_runtime_failure_regressions.py|Linux 沙箱工具缺失或拒绝时禁止执行 Python 或 SQL。验证内存压力线两侧的实际环形队列、顺序、提前退出和预算释放|

## 复测

使用已授权云端 Linux 隔离副本，Python 3.11.10、PyTorch 2.9.1+cu128。CPU 使用单线程，CUDA 使用空闲的单张 A800。GPU 恢复用例需要显式启用，约 8 GiB 以上可用显存。以下命令从项目根目录执行。

```bash
export PYTHONPATH="$PWD:$PWD/data" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NANOCHAT_DTYPE=float32 NANOCHAT_OFFLINE=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TORCHINDUCTOR_COMPILE_THREADS=1
CUDA_VISIBLE_DEVICES='' python -m pytest -q --tb=short \
  tests/test_copy_regressions.py tests/test_lifecycle_regressions.py \
  tests/test_runtime_failure_regressions.py tests/test_published_data_regressions.py \
  tests/test_facts_review.py tests/test_group_advantages.py tests/test_lifecycle_budget.py \
  tests/test_training_optimization.py::test_freeze tests/test_prefetch_budget.py \
  tests/test_indexer_observer.py tests/test_formal_plan.py data/tests/test_capability_tasks.py
CUDA_VISIBLE_DEVICES='' python -m pytest -q tests/test_base_four_step_resume.py
unset NANOCHAT_STRICT_REPLAY NANOCHAT_TRACE_MUON
CUDA_VISIBLE_DEVICES=0 NANOCHAT_TEST_GPU_FOUR=1 python -m pytest -q --tb=short \
  tests/test_gpu_four_replay.py tests/test_learning_audit.py tests/test_muon_chunk_oracle.py \
  tests/test_optim.py tests/test_muon_a800_audit.py tests/test_optimizer_numeric_audit.py \
  tests/test_d32_preflight.py tests/test_update_diagnostics.py
```

## 实际结果

**PASS WITH LIMITATIONS**。本轮新增 33 个参数化展开后的测试项，含 4 个新文件的 30 项、零奖励差异的 2 个额外方法和 1 项编译路径追踪。最终 CPU 组 113 项通过，另从 115 项组合运行中只计 4 项 BASE 续训。A800 组 97 项通过。三组去重合计 214 项，未将中间复测重复计数。

[原始日志与文件 SHA256](../outputs/tests-szXFp8-results.tgz) 的 SHA256 为 `8a03271649057260a2590303cfd04a4bcd9efd6a5ebf77d1442a7a8d280ab39f`。verified.log、final.log 和 gpu.log 为上述三组。legacy.log 为旧实现负对照，11 项按预期失败。旧题的两组固定规则均为 768/768，旧 MID 缺少完整分区，旧奖励路径越过检查到达模型加载。historic.log 记录两份旧 GPU 轨迹在第 3 步被拒绝，新轨迹通过。cpu1.log 保留首次测试假设错误，短序列也会触发 score_gap，最终按实际可见和存活键数检查。

九类风险中，本轮涉及数值、训练、采样边界、注意力、恢复、数据与分词、分布式和队列生命周期。执行了 CPU 双进程覆盖、单卡真实梯度与参数更新。未改性能路径，未重做性能 A/B、全量 CUDA 流和 KV Cache、多卡 NCCL 或全仓回归。环境异常注入仅验证保护行为，未修复宿主机权限与内存压力。模型复制与中文能力仍需独立训练验收。D32 正式训练继续 BLOCKED。
