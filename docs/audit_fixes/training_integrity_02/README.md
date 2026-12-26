# 训练完整性修复与 A800 验收

2026-12-25（UTC+8） · 代码回归 **PASS WITH LIMITATIONS** · 正式长训练 **BLOCKED**

## 修改摘要与影响范围

基准为本地 main 的 `2771ac156d5a7d8de09b9da28bcf20c1e6e1974d` 加未提交工作树。历史报告见 [阶段输入审计](../stage_input_integrity/README.md) 和 [Muon 审计](../../llm_training_audit/muon_a800/README.md)。历史报告保留当时状态。未改原始 mRoPE 测试或放宽容差。按要求未审计数据泄漏。

修改前先复现配置构造失败，核对训练启动、配置读入、模型和缓存、调度和恢复、反向与优化器、奖励和数据读取的调用链。主要风险为旧配置摘要改变、调度把正数变成零、某组只更新状态、奖励越界、重复键静默覆盖、配置验证后被换掉和热路径同步。验收包括历史用例逐名比对、边界数值、真正参数写入、续训、全仓测试和 LCCC-Base 单卡 A/B。

| 问题 | 根因、处理和边界 |
|---|---|
| P1 mRoPE | 现有 Git 历史中 `qsa_rope_type` 只查到测试引入，未找到可直接恢复的实现。补齐 GPTConfig、架构参数、RoPE 校验和 GPT.forward。默认仍为普通 RoPE，默认字段从旧格式摘要中省略。仅 native QSA 显式启用，三轴整数坐标为 [B,T,3]，频率对按时间、高度、宽度循环。使用实际最大坐标扩容，校验设备、边界及文档位置重置冲突。验证等轴退化、不同坐标、前反向、分段 KV、旧配置摘要及新检查点往返。未验证外部多模态权重布局。|
| P1 学习率 | CLI 和阶段曲线拦截 `1e-999` 等解析为零的非零输入。检查实际离散边界、正数缩放、续训峰值、重试与各组有效 LR。FP32 正数下限为 2⁻¹²⁶，拒绝可能被设备冲零的次正规系数，允许显式零。Muon 按矩阵形状修正后校验，AdamW 和 Muon 任一组失败都在参数与状态变更前拒绝。|
| P1 舍入 | 单位量级参数在 BF16、LR 1e-5 和 FP32、LR 1e-12 下都复现了梯度非零、AdamW 状态推进、参数未变。BASE、SFT、RL、阶段优化器启用只读诊断，首步、进入小学习率区间和每 128 步检查一次。每组约 4096 个分散样点，每个有连续梯度的连续张量至少取一个。非零样本梯度且参数样本无变化则警告，无自动放大学习率。存在 GPU 到主机同步，未单测开销。未采到的稀疏变化、跨 rank 抵消、非连续布局和主动冻结需另判，不能保证每个元素均更新。|
| P1 异常奖励 | 先校验奖励头原始类型和值域，再乘系数。阻止极小负数舍入为负零和超大整数转换溢出。覆盖无穷、超界浮点、超大整数、布尔、空值和字符串，已有非有限值和多进程拒绝路径继续保留。|
| P1/P2 启动与并发 | formal、MID、strict policy、训练计划和 tokenizer 入口共用严格 JSON 校验，清理启动文件重复导入。正式计划固定一次读取的 policy，基准 manifest 对同一份字节验证和计算摘要。替换文件测试验证不会二次读取不同策略。未提供跨机器多文件事务或锁。|
| P2 JSONL | 保留原始字节哈希和仅按物理换行切分，复用严格字符串解码器，继续拒绝嵌套重复键、NaN、Infinity 和浮点溢出。覆盖 U+2028、U+0085 和 CR/LF。|
| P3 清理 | 只清理本次涉及的重复读取、导入及校验逻辑。没有对全仓做无调用证明或批量删除。|

### 九类历史风险

1. CUDA 和生命周期经 CUDA 前反向、KV 和 FLA 梯度回归，未新增 stream 或异步拷贝。mRoPE 坐标检查会同步设备。
2. 数值覆盖 FP32/BF16、线性、余弦、平方根、分阶段、旧版调度、边界组和无效更新。
3. 训练路径覆盖 BASE、MID、SFT、RLVR 相关回归及 CLI 冒烟。没有完成生产数据全流程。
4. 采样与上下文边界依靠生成、奖励与位置上限回归，未修改采样算法。
5. KV 和注意力覆盖分段 2+3+1 对整段、检查点初始缓存恢复。FA3 仍有硬件限制。
6. 检查点覆盖原配置摘要、8 步双优化器第 4 步重载、D32 第 50 步重载。不允许切换分块后续训。
7. 数据和 tokenizer 覆盖重复键、物理行、身份校验与真实分词器读入。
8. 分布式与优化器包含双进程错误路径、4 次梯度累积、各组实际参数与 AdamW 两阶矩、Muon 动量、恢复比较。无多卡 NCCL。
9. 性能比较见下。诊断采样、预填充和吞吐测量的适用范围分别列出。

## 结果账本

| 范围 | 通过 | 失败 | 跳过 |
|---|---:|---:|---:|
| 上轮 38 个文件的 547 项逐名复查 | 547 | 0 | 0 |
| 本轮新增用例 | 42 | 0 | 0 |
| tests 目录全套（含环境开关），699.96 秒 | 2672 | 0 | 39 |
| 主套件合并另行启用的用例后去重 | 2707 | 0 | 4 |
| 默认目录外数据和实验、文档、BF16 unittest | 129 + 7 + 5 | 0 | 0 |
| 云主机定向复测 | 99 | 0 | 0 |

主套件补跑为 Qwen 离线 26 项、FLA 梯度 8 项和进程恢复 1 项。剩余 4 项是 FA3 不选择 FP16、2 项 FA3 内核缓存和硬件要求、1 项缺少真实 ModelScope LongBench 数据。全套仅收到未启用 TF32 的性能提示，未降低 FP32 精度。

WSL Linux 上使用 Python 3.12.3，PyTorch 2.9.1+cu128，RTX 4060 Ti。Qwen 使用离线专用环境。隔离目录第一次全套运行 2629 通过、1 失败、39 跳过，缺少被 Git 忽略的本地 MID 和教师数据。仅在本地补齐实际夹具后重新跑完整套件。新增测试早期两处错误来自对字符串字段使用数值比较，改为精确字典比较。A800 首轮定向 97 通过、2 失败，由对 CPU 加载测试全局强制 BF16 引起，撤销环境覆盖后同 99 项全部通过。两个云端定向批次、完整批量筛查和确定性对照显式关闭编译，不用它们证明编译稳定性。各批次有重叠。

### JSONL 配对基准

旧组为变更前每次构造严格 JSON 解码器，新组为复用同样的解析规则。交替顺序，预热两对。读取每轮 12000 行共 20 对，逐对检查对象及原始哈希。CPT 每轮 128 行、4 步、累积 2、FP32、SDPA，10 对，逐对核对终态权重哈希与验证损失。耗时包括读入、训练和保存。表中各组列为中位数，变化列为逐对速度比的中位数。

| 指标 | 旧组 | 新组 | 配对速度变化 |
|---|---:|---:|---:|
| ASCII 行/秒 | 439080 | 953644 | +119.16% |
| 中文行/秒 | 437016 | 906849 | +107.81% |
| CPU 四步耗时 | 48.33 ms | 49.32 ms | −1.01% |
| RTX 4060 Ti 四步耗时 | 68.05 ms | 67.72 ms | +0.74% |

读取收益明确，小模型端到端变化较小且方向不同。未直接与宽松解码器比较，无法断言历史 4%～6% 退化在所有负载下消失。LCCC-Base 的 D32 路径读 parquet，不能用于推算 JSONL 收益。

## A800 数值与性能

单卡 NVIDIA A800 80GB PCIe，SM80，驱动 535.104.05，Python 3.11.10，PyTorch 2.9.1+cu128，CUDA 12.8。LCCC-Base，D32 共 1,762,000,986 参数，宽 2048，序列长 2048，DSA top-128、间隔 4、独立文档、FIM 0.1，种子 42。沿用合并入口 `runs/ampere.sh`。

### 完整批量，正反两轮

每组 2 步，microbatch 1，累积 128 次，262144 输入 token/步。每组两步 508972 个有效目标，验证 12 个文档共 7770 个计分字节。第一轮先 0 后 4，使用首轮源码。第二轮先 4 后 0，直接从已发布的最终目录运行。两版之间修改了奖励、学习率解析和测试，未更改 Muon 内核。计划文件的 SHA-256 相同。两轮合并仅作描述，采用有效目标总数除以训练步总时长。

| 顺序 | chunk | 平均秒/步 | 有效 token/s | allocated MiB | reserved MiB | 验证 BPB |
|---|---:|---:|---:|---:|---:|---:|
| 第一轮先 | 0 | 37.762 | 6739.18 | 38724.28 | 63800 | 3.901543 |
| 第一轮后 | 4 | 38.193 | 6663.16 | 32186.93 | 45304 | 3.901543 |
| 最终轮先 | 4 | 38.183 | 6664.93 | 32186.93 | 45304 | 3.901543 |
| 最终轮后 | 0 | 37.964 | 6703.43 | 38724.28 | 63800 | 3.901543 |

两轮各组末步损失 10.308878，梯度范数 1.645321。分块 4 峰值分配减少 6.384 GiB（16.88%），两轮吞吐变化分别为 −1.13% 和 −0.57%，合并 6721.26 → 6664.04 有效 token/s（−0.85%）。最终轮每秒采样的设备显存峰值为 64349 → 45853 MiB，训练窗口 GPU 利用率 98.65% → 98.45%。每组样本短，不能证明稳定降速。显存足够时保持 0，分块 4 的实证价值是省显存。

**完整批量 BPB 精确相等检查未通过。** 上表按六位小数展示。复查原始 result.json 和两步更新记录，组内逐步有效目标数、损失总和、优化器统计、学习率和溢出数完全一致。验证 BPB 有如下差异。

| 轮次 | 非分块 BPB | 分块 4 BPB | 差值 |
|---|---:|---:|---:|
| 首轮 | 3.901542657201065 | 3.9015427616744387 | +1.04473×10⁻⁷ |
| 最终轮 | 3.901542704302620 | 3.901542712270928 | +7.96831×10⁻⁹ |

此前 A800 审计的非确定性 A/A 在第二步更新前已出现反向梯度差异。本次未证明具体算子或所有差异的根因，不能直接判定为分块引入，也不能声称完整批量逐位一致。严格检查结论保存在 `results.json` 的 `full_batch_checks`。给复核命令附加 `--require-identical-bpb` 即可复现非零退出，见 `strict-bpb.log`。未放宽任何原有容差。

### 100 步逐步一致性

最终源码上运行确定性单卡对照，每步一条 2048 token 序列，每组共 199205 个有效目标。非分块连续训练，分块 4 在 50 步后保存权重、优化器、待消费数据游标和 CPU/CUDA RNG，重建后继续 50 步。逐步检查数据、logits、损失、梯度、范数、裁剪、参数、优化器及 RNG，张量要求有限且字节相同。首步损失 10.397514，末步 6.477871、梯度范数 1.462784。100 步全部一致。末步公共权重 SHA-256 为 `407a75d828ee8c9f6887803d4991ade3399898a253f78ead4defb4306ba2927e`。哈希在逐张量比较通过后计算一次。此处是临时文件重载测试，未验证 128 次累积下的完整模型逐位等价或进程崩溃恢复。

### 融合交叉熵

首轮代码、非分块、SDPA、预取，每步 2048 输入 token。每组预热 5 步、测量 100 步，单次配对，各计入 199020 个有效目标。原始与融合分别为 1990.24 和 1991.03 有效 token/s，均时 999.98 和 999.59 ms，峰值分配 38728 和 38732 MiB。末损失 5.121367 和 5.119947，验证 BPB 2.665811 和 2.665204。差异 +0.04% 不足以支持加速结论，数值轨迹也有差异。图捕获与重放均为零，未修改文档隔离或 DSA 以强开图。

## 发布和复核

云端主目录 `/hy-tmp/nanochat-a800`，验证副本 `/hy-tmp/nanochat-review-02`，旧文件备份 `/hy-tmp/nc-review-02-backup`。比较自上次云包以来的 29 个差异文件，包含本轮开始前已有的本地修改。先确认旧文件与上次包一致或已是目标版本，再按清单增量更新。没有删除远端其他文件，没有修改数据、历史检查点或 GitHub。WSL 全套测试前后、云端发布后及反向 A/B 前后，869 个文件校验一致。清单 SHA-256 为 `c60ce5a167afa9736fb95afc459e0daa546794a71cc2176e83ba46c4637c7f66`。

原始记录在仓库 `outputs/training_integrity_02/`，云上原件在主目录的同名相对路径。主套件 XML 与逐名统计见 `wsl/final.xml` 和 `wsl/suite.json`。云端 `rc2tests.log` 为带错误环境的首次运行，`rc2auto.log` 为重跑。`report/summary.csv`、`report-telemetry/summary.csv`、`ce100/metrics.csv` 和 `resume100.log` 对应两轮完整批量、融合 CE 及恢复。可用 [verify.py](verify.py) 复算，不需要训练数据或 GPU。归档未包含训练数据或权重。

### 复跑要点

在已有依赖、离线分词器及本地夹具的 WSL Linux 环境运行，Qwen、FLA 等可选依赖分环境执行。JUnit 历史清单来自上一轮 verified.xml 和 more3.xml，按类名和用例名与当前 final.xml 比对。

```bash
source ~/.venvs/nanochat-fa2-cu128/bin/activate
export NANOCHAT_OFFLINE=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH="$PWD:/home/dev/ncaudit.V8vnldxj/deps" NANOCHAT_4060_PYTHON="$VIRTUAL_ENV/bin/python"
NANOCHAT_RUN_SFT_TRAJECTORY=1 NANOCHAT_TEST_TEXT_CHAIN=1 NANOCHAT_RUN_PRECISION_MATRIX=1 python -m pytest -q -ra --tb=short --junitxml=/tmp/nanochat-full.xml
NANOCHAT_RUN_CAMPAIGN_SMOKE=1 python -m pytest -q tests/test_campaign_process.py
PYTHONPATH="$PYTHONPATH:$HOME/.venvs/nanochat-fla-0.6.2" python -m pytest -q tests/test_full_sequence.py::test_fla_gradients
PYTHONPATH="$PWD/data:$PYTHONPATH" python -m pytest -q data/tests data/data_auditor/tests experiments --ignore=experiments/bf16_feasibility/tests
python -m pytest -q docs/audit_20261215/test_audit.py
python -m unittest -v experiments.bf16_feasibility.tests.test_precision
QDIR=$(mktemp -d)
PYTHONPATH="$PWD" QWEN_REGRESSION_DIR="$QDIR" QWEN_REGRESSION_DATA=/mnt/d/LLM数据集/LCCC-base-split QWEN_REGRESSION_STEPS=3 QWEN_STRESS_REQUESTS=64 ~/.local/share/qwen3-fixed/qvenv/bin/python -m pytest -q tests/test_qwen_live.py
for d in cpu cuda; do
    PYTHONPATH="$PWD/tests:$PYTHONPATH" python docs/audit_fixes/training_integrity_02/paired_reader.py "$d"
done
python docs/audit_fixes/training_integrity_02/verify.py outputs/training_integrity_02
```

云端需同型号单卡、现有 LCCC 目录及分词器，输出使用新的临时路径。下列命令在已发布版本复跑相同工作负载。

```bash
cd /hy-tmp/nanochat-a800
source .venv/bin/activate
export PYTHONPATH="$PWD:$PWD/tests" NANOCHAT_BASE_DIR=/hy-tmp/lccc-bpe
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_CACHE_DIR=/hy-tmp/inductor
export NANOCHAT_SOURCE_COMMIT=2771ac156d5a7d8de09b9da28bcf20c1e6e1974d
export PYTORCH_ALLOC_CONF=expandable_segments:True
OUT=$(mktemp -d /hy-tmp/nc-check.XXXXXX)
unset NANOCHAT_DTYPE
TORCH_COMPILE_DISABLE=1 python -m pytest -q tests/test_training_integrity_review.py tests/test_rope_cache.py tests/test_verified_bonus_only.py tests/test_text_integrity.py tests/test_launch_text.py
bash runs/ampere.sh a800 --muon-audit --memory --chunks 0 4 --budget 550 --output "$OUT/d32"
bash runs/ampere.sh a800 --benchmark --case ce --depth 32 --length 2048 --tokens 2048 --batch 1 --warmup 5 --steps 100 --repeats 1 --backbone dsa --backend sdpa --prefetch --scratch /dev/shm --output "$OUT/ce100"
NANOCHAT_DTYPE=bfloat16 TORCH_COMPILE_DISABLE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 python -u -m scripts.muon_pair --plan "$OUT/d32/plan.log" --data /hy-tmp/datasets/LCCC-Base/parquet/lccc_base --tokenizer /hy-tmp/lccc-bpe/tokenizer --chunk 4 --steps 100 --resume
NANOCHAT_DTYPE=bfloat16 bash runs/ampere.sh a800 --muon-audit --memory --chunks 4 0 --budget 425 --output "$OUT/reverse"
```

## 验收边界

仅有一张 A800。A100 40GB、真实多卡 NCCL、完整批量分块长期收敛、全优化联合稳定性、10000 步和生产 BASE 至 RLVR 全程仍未验证。完整批量单步约 38 秒，按当前吞吐粗估 10000 步约 105 GPU 小时，未包含评估和保存。正式分块限制仍在，没有启动无人值守长训练。峰值分配量低于 40 GiB 不能证明 A100 40GB 能容纳完整作业。
