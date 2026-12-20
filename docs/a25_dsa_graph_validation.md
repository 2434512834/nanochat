# A25 DSA Graph 逐层验收

**正式验收 BLOCKED。** 双层模型前反向通过逐位对照。正式 32 层独立文档 DSA 在生产准入阶段被拒绝，无法在此路径验证联合捕获或资源收益。

## RTX 4060 Ti 16GB 最终决策

维持现有正式 Base/SFT 训练配置，包括当前 Attention 实现、GQA 配置、独立文档隔离与 CUDA Graph 默认配置。32 层 DSA 暂不启用。保留独立的双层 BF16 DSA 实验及 2048、4096 全部通过记录，包括 MuonAdamW 八步验收。DSA 的正式训练性能收益为 UNKNOWN。

1. **实验与生产隔离。** DSA 实验代码仅通过独立实验入口运行，禁止自动改变正式 Base/SFT 执行路径。
2. **回归保护。** 每次修改 DSA，均须在 WSL 重新执行 2048、4096 双层 BF16 的逐层输出、Top-K、KV、文档隔离、前反向及 MuonAdamW 八步对照，并保存两组结果。
3. **生产准入。** 正式默认配置的变更以完整的 32 层联合编译、训练正确性、优化器与 Graph 稳定性，以及正式吞吐、显存和反向实测均通过为前提。

结构化决策文件只记录本机的准入决策。仓库仍保留 32 层 DSA 配方作为研究依据，配置文件本身没有被改写。[决策 YAML](../outputs/a25_dsa_validation/decision.yaml)

## 实测

WSL、RTX 4060 Ti、BF16、SDPA、两层、宽 64、双头、Top-K 8、score gap 4。对照组走同一个现有 chunked DSA 前反向。测试组直接使用手动 Graph，正式路线不改动。固定种子 2026，改变 token 和文档边界；优化器保持图外。

| 门禁 | 2048 | 4096 |
|---|---|---|
| 两层 hidden states、最终 logits | 三套边界逐位一致 | 三套边界逐位一致 |
| Top-K 候选、分数、并列顺序、无效填充 | 64 块/批；逐位对照通过 | 128 块/批；逐位对照通过 |
| KV 收集内容和索引、有效槽文档归属 | 通过 | 通过 |
| 修改文档 A 后重放，后续文档 logits | 最大绝对差 0 | 最大绝对差 0 |
| 逐层 attention 输入及参数梯度 | 8 次执行，5 次 replay，零回退，最大差 0 | 同左 |
| Base 使用的 MuonAdamW 类 | 8 次更新，参数与 24 个状态张量逐位一致 | 8 次更新，参数与 24 个状态张量逐位一致 |
| 32 层整模型 torch.compile + Graph | BLOCKED | BLOCKED |
| 正式吞吐、峰值 allocated/reserved、反向耗时或其他资源收益 | NOT_RUN | NOT_RUN |

捕获后以不同分段重复 replay。逐块记录了候选 ID、裁剪前分数、可见性、裁剪后有效槽及实际 gather 的 K/V 内容。非有限填充保留固定宽度，任意有效槽均属于同文档。并列分数按候选原始位置升序。无效槽可以物理读到其他段，注意力屏蔽其贡献。逐层梯度对照覆盖 Q、K、V、输出投影和三个索引投影。本轮没有发现复现的数值或隔离缺陷，无生产修复。

## 正式阻断与复现

重新运行 A23 预检，生产 blocker 对正式 32 层、1,762,000,986 参数、独立文档配方，在 2048 和 4096 均返回 `hybrid attention requires continuous input and a full-sequence backend`。这项检查使用真实结构的 meta 模型，没有启动 32 层编译或训练。没有修改文档隔离或准入规则来强行进入性能测试。小模型 MuonAdamW 对照只覆盖优化器实现的更新及状态写入，正式 batch、调度、checkpoint 和长期稳定性仍未验证。

按正式模型及单卡优化器分组计算，权重 6.56 GiB、梯度 6.56 GiB、MuonAdamW 张量状态 7.07 GiB。稳定训练更新至少需同时容纳 20.20 GiB，超过实测设备容量 16.00 GiB。该值未计激活、工作区、临时张量和 Graph 私有池，也不是前反向单独运行的实测峰值。P2 受现有 Base 准入条件阻断。即使以后放开准入，本机也无法按当前单卡内存布局完成 P3 的正式更新对照。P4 未执行，P5 保留当前正式配置。[显存计数脚本](../outputs/a25_dsa_validation/formal_memory.py) · [原始字节数](../outputs/a25_dsa_validation/formal-memory.json) · [4096 MuonAdamW](../outputs/a25_dsa_validation/muon-4096.jsonl)

```bash
export PYTHONPATH=.:$HOME/.venvs/nanochat-fla-0.6.2
py=~/.venvs/nanochat-fa2-cu128/bin/python
for n in 2048 4096; do
    "$py" outputs/a25_dsa_validation/trace.py "$n"
    "$py" outputs/a25_dsa_validation/backward.py "$n"
done
"$py" outputs/a25_dsa_validation/backward.py 2048 --muon
"$py" outputs/a25_dsa_validation/backward.py 4096 --muon
"$py" outputs/a23_cuda_graph/preflight.py
"$py" outputs/a25_dsa_validation/formal_memory.py
```

[逐层与选择记录 2048](../outputs/a25_dsa_validation/trace-2048.jsonl) · [4096](../outputs/a25_dsa_validation/trace-4096.jsonl) · [梯度 2048](../outputs/a25_dsa_validation/backward-2048.jsonl) · [4096](../outputs/a25_dsa_validation/backward-4096.jsonl) · [MuonAdamW](../outputs/a25_dsa_validation/muon-2048.jsonl) · [正式准入](../outputs/a25_dsa_validation/formal-preflight.jsonl)

## 正式配置冻结与实验隔离复验

最终状态为 **KEEP_CURRENT_PRODUCTION_CONFIG**，**DSA_STATUS = EXPERIMENTAL_ONLY**，**PRODUCTION_DSA = DISABLED**，**FORMAL_32_LAYER_DSA = BLOCKED**，**PERFORMANCE_VALIDATION = NOT_RUN**。

开始前检查了 `main`、未提交文件及近期提交，最近一次为 `2295781 Reduce DSA attention allocations`。比较基准是本轮开始时的工作区，其中已有用户改动。冻结清单对 17 个训练源码、配方与本地 Base 数据文件记录 SHA256，逐项复核均相同。其余正式文件也没有被本轮编辑。没有创建提交、切换分支或改写历史结果。[Git 初始状态](../outputs/a25_dsa_validation/freeze/git-before.txt) · [近期提交](../outputs/a25_dsa_validation/freeze/git-recent.txt) · [冻结指纹](../outputs/a25_dsa_validation/freeze/frozen-paths.json)

| 项目 | 本轮前 → 本轮后 |
|---|---|
| 普通原生 Base | GQA-2 → GQA-2，GQA-2/4 的 KV 头数仍为 2/4 |
| Attention 后端 | 默认仍由运行环境和硬件配置解析，4060 profile 仍为 FA2 |
| 独立文档 | 新 Base 默认启用，恢复继续继承 checkpoint 策略 |
| CUDA Graph | Base 沿用硬件 profile 的解析，SFT 默认 on，独立文档 DSA 仍被准入规则拒绝 |
| MuonAdamW | 矩阵 LR 0.02、weight decay 0.28、Newton–Schulz 5 步及其余配置保持原样 |
| Tokenizer 与数据 | RustBPE 加载器、默认词表 32768、数据路径及数据指纹保持原样 |

A25 探针只从输出目录显式执行，直接构建双层模型，使用随机生成的张量，不使用正式 tokenizer、语料或 checkpoint。新增测试检查生产源码没有 A25 探针依赖，原生 Base 默认构造 GQA-2，SFT 沿用所选 Base/恢复 checkpoint，且 SFT CLI 拒绝 `--attention=dsa`。模型层保留原有 DSA 实现和显式研究参数。仓库中已有的 32 层 DSA 配方也是显式输入，冻结范围不包含删除这类配方或破坏历史 DSA checkpoint 的读取。

### 执行与产物

在仓库根目录的 WSL 中执行。以下复现命令写入独立目录，避免覆盖验收记录。

```bash
set -e
export PYTHONPATH=.:$HOME/.venvs/nanochat-fla-0.6.2 OMP_NUM_THREADS=4
d=outputs/a25_dsa_validation
p=~/.venvs/nanochat-fa2-cu128/bin/python
out=$(mktemp -d "$d/replay.XXXXXX")
cp "$d/freeze/frozen-paths.json" "$out/"
for n in 2048 4096; do
    "$p" "$d/trace.py" "$n" > "$out/trace-$n.jsonl" 2> "$out/trace-$n.log"
    "$p" "$d/backward.py" "$n" --muon > "$out/muon-$n.jsonl" 2> "$out/muon-$n.log"
done
"$p" "$d/verify_freeze.py" "$out"
"$p" -m pytest -q tests/test_a25_production_freeze.py tests/test_base_preflight_launch.py \
    tests/test_base_signal_resume.py tests/test_sft_answer_span.py tests/test_chat_sft_offline.py \
    tests/test_embedding_precision_optimizer.py tests/test_dataloader_resume.py
"$p" -m pytest -q tests/test_a25_production_freeze.py tests/test_gpu_profiles.py tests/test_dsa.py
```

| 验收对象 | 状态 | 实测 |
|---|---|---|
| 2048 / 4096 双层 BF16 回归 | PASS | 各三组边界，干扰 logits 最大差为 0；各八次更新、24 个状态张量逐位一致、5 次 replay、零回退 |
| Base/SFT、恢复、优化器、数据回归 | PASS | 83 passed |
| CUDA Graph、DSA 与冻结单测 | PASS | 20 passed |
| 正式 32 层联合编译及完整训练 | BLOCKED | 独立文档准入拒绝；正式单卡更新的常驻内存下限也超过本机容量 |
| 正式吞吐与显存收益 | NOT_RUN | 正式正确性门禁尚未通过 |
| 长时间正式 Base/SFT 全链路训练 | NOT_RUN | 本轮只运行针对性回归和可在 16GB 内运行的探针 |

本轮只新增正式配置测试 `tests/test_a25_production_freeze.py`、校验器 `outputs/a25_dsa_validation/verify_freeze.py` 及 `freeze/` 下的证据，更新本报告。测试锁定默认选择与准入规则，校验器核对两个长度的逐步验收和冻结 SHA256，证据目录保存前态与本次测试输出。源码、配置及旧测试记录未被覆盖，无预期训练行为变化。

[Base/SFT 回归日志](../outputs/a25_dsa_validation/freeze/pytest.log) · [Graph/DSA 回归日志](../outputs/a25_dsa_validation/freeze/pytest-graph.log) · [GPU 逐步与文件指纹验收](../outputs/a25_dsa_validation/freeze/verification.log) · [日志与原始数据 SHA256](../outputs/a25_dsa_validation/freeze/SHA256SUMS)
