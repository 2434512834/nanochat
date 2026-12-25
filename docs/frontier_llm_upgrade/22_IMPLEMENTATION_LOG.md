# 22 变更清单与复现

## 版本边界

起点 ce3656fa8eedbbd4c56006c91279eadbd35d64ea。见 [修改前记录](01_REPOSITORY_BASELINE.md)。工作期间共享分支先后出现 2d1f7f6、1d88b3f、cd653c8。复核时 HEAD 与本地 origin/main 指向 cd653c842443d208b06b96d3e91307753fcd1327。此轮没有执行 git add、提交或推送。已进入并行提交的文件仍列入范围。没有还原他人改动。

[基线核查](../../outputs/frontier-1645/raw/before-check.log) 中 903 项内容一致。[云端基线](../../outputs/frontier-1645/raw/lf-before.sha)、[分块实验](../../outputs/frontier-1645/raw/lf-current.sha)、[单卡快照](../../outputs/frontier-1645/raw/lf-final.sha) 和 [CPU 集成](../../outputs/frontier-1645/raw/lf-merged.sha) 分离。清单为选定后缀文件 LF SHA-256，不是整仓、权重或数据备份。两个实验文件在隔离版放在 tests/，正式目录移到 experiments/frontier_dsa/，避免未装补丁时被默认收集。单卡回归使用明确节点。DSA 模型源码在撤回补丁后与改前 LF 哈希一致。

快照比较记录共 923 项中 29 项不同。按 [差异](../../outputs/frontier-1645/workspace-drift.sha) 补同步 56 个路径，在单独目录禁用 CUDA 做 CPU 集成复验。之后再比 945 项时有 13 项变化，其中两项是上述实验文件改名，另含检查点、训练控制和生命周期改动。见 [后续差异](../../outputs/frontier-1645/merged-drift.sha)。交付结论不覆盖异步新修改，正式发布前应冻结最终工作树并重验。

## 复现入口

激活项目 Linux 环境并从仓库根目录运行。脚本禁用联网与 torch.compile，拒绝多进程启动环境，使用新目录。CPU 入口不访问 CUDA。硬件测试需另有可用预算。

```bash
bash scripts/frontier_acceptance.sh smoke
bash scripts/frontier_acceptance.sh cpu
python -m scripts.frontier_capacity --json
python -m data.capability_audit --count 1000 --seed 42
```

独立的真实 BASE 训练回归使用 [四步配置](../../runs/frontier_single_4.args)，自身生成微型数据及 tokenizer，实际参数见 [日志首行](../../outputs/frontier-1645/prod_base/full-0.log)。下例为 CPU。GPU 复现方式为 CUDA_VISIBLE_DEVICES=0 bash scripts/frontier_acceptance.sh cuda。CUDA 包装入口的等价子命令已经逐项运行，包装器只实际运行过 CPU 模式。

```bash
set -euo pipefail
mkdir -p outputs
root=$(mktemp -d outputs/strict4.XXXXXXXX)
mapfile -t settings < <(tr -d '\r' < runs/frontier_single_4.args)
CUDA_VISIBLE_DEVICES="" NANOCHAT_OFFLINE=1 TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=1 \
  PYTHONPATH="$PWD:$PWD/tests${PYTHONPATH:+:$PYTHONPATH}" python -u tests/frontier_replay.py \
  --device cpu "${settings[@]}" --out "$root/run"
```

[生命周期命令与回滚](09_PRETRAINING.md) · [MID](10_MID_TRAINING.md) · [SFT](11_SFT.md) · [奖励](13_REWARD_MODEL.md) · [策略](14_REINFORCEMENT_LEARNING.md) · [评测](19_EVALUATION.md) · [恢复](20_CHECKPOINT_RECOVERY.md)。不得把历史 tmux 脚本当作可重复使用的训练命令，内含旧路径与截止时刻。

## 变更路径

清单按功能列出本轮写入或共同接线的文件。共享文件仅指相关代码块。阶段开始时不同步的其他代码、数据、配置不计入本轮成果。分布式入口未运行。

### 数据及评测

- [data/capability_audit.py](../../data/capability_audit.py)
- [data/capability_tasks.py](../../data/capability_tasks.py)
- [eval/strict.py](../../eval/strict.py)
- [eval/strict_evidence.py](../../eval/strict_evidence.py)
- [eval/strict_run.py](../../eval/strict_run.py)
- [tests/test_diverse_facts.py](../../tests/test_diverse_facts.py)
- [tests/test_strict_evidence.py](../../tests/test_strict_evidence.py)

### 正式训练链

- [nanochat/local_recipe.py](../../nanochat/local_recipe.py)
- [nanochat/training_routes/exposure.py](../../nanochat/training_routes/exposure.py)
- [nanochat/training_routes/pipeline_audit.py](../../nanochat/training_routes/pipeline_audit.py)
- [scripts/formal_plan.py](../../scripts/formal_plan.py)
- [scripts/launch_text.py](../../scripts/launch_text.py)
- [scripts/mid_train.py](../../scripts/mid_train.py)
- [scripts/sft_cycle.py](../../scripts/sft_cycle.py)
- [scripts/stage_train.py](../../scripts/stage_train.py)
- [scripts/text_inventory.py](../../scripts/text_inventory.py)
- [scripts/training_cycle.py](../../scripts/training_cycle.py)
- [runs/base_equal_context.example.json](../../runs/base_equal_context.example.json)
- [tests/test_frontier_mid_sft.py](../../tests/test_frontier_mid_sft.py)
- [scripts/chat_sft.py](../../scripts/chat_sft.py)

### 显式分布式开发

- [scripts/base_train.py](../../scripts/base_train.py)
- [scripts/distributed_acceptance.py](../../scripts/distributed_acceptance.py)
- [scripts/distributed_train.py](../../scripts/distributed_train.py)
- [scripts/distributed_checkpoint.py](../../scripts/distributed_checkpoint.py)
- [nanochat/distributed/__init__.py](../../nanochat/distributed/__init__.py)
- [nanochat/distributed/archive.py](../../nanochat/distributed/archive.py)
- [nanochat/distributed/fsdp.py](../../nanochat/distributed/fsdp.py)
- [nanochat/distributed/reducer.py](../../nanochat/distributed/reducer.py)
- [nanochat/distributed/runtime.py](../../nanochat/distributed/runtime.py)
- [nanochat/distributed/topology.py](../../nanochat/distributed/topology.py)

### 单卡预检与重放

- [scripts/frontier_capacity.py](../../scripts/frontier_capacity.py)
- [scripts/frontier_acceptance.sh](../../scripts/frontier_acceptance.sh)
- [tests/test_frontier_capacity.py](../../tests/test_frontier_capacity.py)
- [tests/frontier_replay.py](../../tests/frontier_replay.py)
- [runs/frontier_single_4.args](../../runs/frontier_single_4.args)

### 未发布候选

- [experiments/frontier_dsa/candidate.patch](../../experiments/frontier_dsa/candidate.patch)
- [experiments/frontier_dsa/frontier_dsa_layer.py](../../experiments/frontier_dsa/frontier_dsa_layer.py)
- [experiments/frontier_dsa/probe_dsa.py](../../experiments/frontier_dsa/probe_dsa.py)

实验过程中 nanochat/attention/dsa.py、scripts/training_cli.py 和 scripts/base_train.py 的候选接线已全部撤回。原测试从 experiments/frontier_dsa/test_frontier_dsa.py 等价改名为 probe_dsa.py，仅更新说明。git apply --check experiments/frontier_dsa/candidate.patch 通过。只可在匹配快照的隔离副本应用，运行 python -m pytest -q experiments/frontier_dsa/probe_dsa.py。不得发布补丁。撤回时弃用实验副本，保留原始结果。

## 交付物

本目录 00–24、capability_matrix.xlsx、implementation_status.json、benchmark_results.json。原始数据保存在 [outputs/frontier-1645](../../outputs/frontier-1645/)，包含改前状态、源清单、增量传输包、回放日志、运行记录与表格生成材料。机器清单见 [implementation_status.json](implementation_status.json)。[单卡证据包](../../outputs/frontier-1645/evidence.tgz) SHA-256 为 4cf6bbeefeff8c4f6c0a489296e7cf1a48ac58d2ed9a2559a0f8fc342747a770。[CPU 集成包](../../outputs/frontier-1645/latestresult.tgz) 为 e24c73f18f526955eacd8da72d40c282ceaef70468a39b930c45e5f77b3903d1。两包均与云端摘要核对，历史权重未带回。
