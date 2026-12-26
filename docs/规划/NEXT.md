# 接续说明

已按可见清单登记 A01–A30，参见 [验收报告](../变更记录/FULL_DEVELOPMENT_REPORT.md)、[逐项状态](../../work_items.csv) 和 [WSL 命令](../运行与评测/a01_a30_usage.md)。总评 FAIL。保留原始结果，接续时只推进未验收项。

1. A17 默认 1M 的 128 个末位 logits 中第 83 号差 0.00097641349。原容差 1e-5，不能以贪心一致替代。外部 FA2 单分片同种子四档通过。下一步优先验证不同种子和上游提供一致归约的条件。更换默认实现前还需考察吞吐、预填充、只读缓存与跨设备差异。复测时选择空闲单卡，初始参数和输入种子保持相同。
2. A18 已修正 TF32 下 GQA 选词不一致。后续优化 32K 单步延迟和强制数学后端显存时需同时保留两个原失败种子与精度回归。
3. 独立保密题、中文领域课程、真实 OCR、语音、视频和四模态对齐集缺失。先核验新数据来源与跨集泄漏，按真实开发题和留出题分开验收。不得把 0 分或无效输出计为能力达标。BASE 终评、全阶段中断等价与正式权重能力尚未验证。
4. A25–29 仅限单进程静态检查。运行时限制保持原样。未获新的授权与硬件条件前，继续排除多卡、进程组、Agent 改动和测试。

在 WSL 仓库根目录，以下两条故意分开运行。第一条应在本轮所测条件下返回非零退出，第二条为已通过的显式配置。

```bash
source ~/.venvs/nanochat-fa2-cu128/bin/activate
unset RANK LOCAL_RANK WORLD_SIZE MASTER_ADDR MASTER_PORT
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCHDYNAMO_DISABLE=1 NANOCHAT_OFFLINE=1
D="$(mktemp -d)"
python -m scripts.probe_native_context --device cuda --verify-update --lengths 1048576 --output "$D/default.jsonl"
python -m scripts.probe_native_context --device cuda --verify-update --fa2-single-split --lengths 1048576 --output "$D/single.jsonl"
```

本轮新检查点与测试证据保存在 [独立归档](../../outputs/full_development_01a2afb7/)。临时环境和原路径见报告。工作树有并行修改，接续前先重读 AGENTS.md 与审计规范，核查工作区状态，不要用基线覆盖新改动。
