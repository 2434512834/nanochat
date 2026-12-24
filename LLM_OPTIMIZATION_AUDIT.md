# Nanochat 训练优化与数值审计

**初审结论　FAIL。修复后专项结论　PASS WITH LIMITATIONS。** 初审复现了短训练的衰减、独立 MTP 预测层与后续目标的衔接、`qwen4` 文字配置的融合损失三类阻断错误。后续按用户授权修改了本地代码。第七节给出每项修改、真实入口复测和仍未验证的范围。第一至六节保留修复前证据，不能作为当前代码缺陷的直接判断。

## 审计边界与复核设计

本地文件基线采用 SHA-256 前 12 位，`scripts/base_train.py` 为 `DE878C76EF1A`，`nanochat/gpt.py` 为 `A7CEE82EF711`，`nanochat/optim.py` 为 `82CB1E290387`，`scripts/chat_sft.py` 为 `4A89952045A2`。按用户要求未读取版本库状态。初审阶段仅新增报告，后续修复不改原有训练产物。代码位置均从仓库根目录计，初审行号对应这份基线。

核查顺序为训练入口 → 实际参数组 → 前向数据类型和损失 → 累积与归约 → 更新前校验 → 参数与状态写回 → 保存及恢复。预先关注的失效模式有有限损失掩盖更新异常、异步缓冲复用、掩码导致有效样本数变化、分片同步错序及保存状态与配置不一致。以单步数值对照、小模型多步、两进程故障注入、真实 CUDA 入口和专项回归区分证据等级。本报告的“已接入”表示存在可达调用链，未执行的组合均保留验证缺口。全仓测试范围和九类历史风险见 [总报告](LLM_FULL_AUDIT.md)。

## 一、应优先处理的发现

|编号|级别与范围|证据及后果|建议与验收|
|---|---|---|---|
|OPT-01|P0，短 BASE 计划，含 4060 脚本默认设置|Muon 的实际学习率与衰减系数之积可大于 2，原本用于缩小权重的项会翻转且放大参数。见下方实测。|启动前计算所有组的最坏值，强制拦截会翻转的配置。独立的短跑验收可显式关闭 Muon 衰减。比较受控零梯度与真实训练两类轨迹。|
|OPT-02|P0，本地 `qwen4` + BASE 启用融合 CE|GPU 覆盖模型初始化的限制，训练强制软截断，普通验证与推理保持原值。真实 CUDA 下可令梯度反向。|让配置解析与模型共享同一 logits 规则。用户显式要求不兼容融合时提前报错，或提供无截断融合内核。逐元素比较损失、梯度和多步参数。|
|OPT-03|P0，启用专用 MTP 层而目标未使用它|五个可训练张量没有梯度，混合优化器拒绝整步。已复现无 MTP 目标 → 带目标 → 再无目标的失败、成功、失败序列。|在建模前校验目标与结构。转阶段时显式冻结不用的头并按名称重建组或继续训练该头。验证 BASE → SFT → RL 及热启动、续训。|
|OPT-04|P1，导入逻辑上无效的优化器状态|形状检查可通过，动量含 NaN 或步数为负仍可写坏参数。缺整项状态可重置历史。|精确续训逐组校验参数身份、状态覆盖、有限性、二阶矩非负及步数。只在明确迁移时放行旧格式，全 rank 预检后才写回。|
|OPT-05|P1，后训练显式 BF16，来源 Embedding 已是 BF16|普通 AdamW 缺浮点主副本，微小增量可长期被舍弃。CPU 算子实验中 1,024 个有效位置只有 3 个改变。|优先保留 FP32 嵌入及矩。监视命中行的非零梯度、可见更新与主副本更新。对同源检查点做多步 CUDA 比较。|
|OPT-06|P1，Stage 数据并行，单 rank 缺梯度|同步循环里本地直接抛错，其他 rank 仍进入归约。两进程 Gloo 故障注入出现对端断开。|在第一次梯度归约前汇总全 rank 预检结果。真实 NCCL 注入缺梯度、读失败和异常退出，所有进程应有界退出且无半成品。|
|OPT-07|P1，非默认 BASE 优化器转 SFT|SFT 默认尝试加载旧矩，但新建优化器默认 `ns_steps=5` 和 `gdn_qkv_split=whole`，无法继承非默认参数组契约。|先比较组拓扑、参数名及策略。可兼容的明确迁移，不兼容的在启动时说明重新初始化的含义。验证 5、8 次迭代和三种 GDN 分组。|
|OPT-08|P2，SFT、RL 的调度语义与日志|按更新前进度取样，默认 SFT 固定 N 步可能永远不使用末端值，RL 跳过后最后 LR 更高。|文档和元数据同时区分曲线端点、最后一次实际 LR 和成功更新数。保留旧版恢复语义，补 N=1、2、多次中断回归。|
|OPT-09|P2，混合精度和归约顺序|小梯度接近 AdamW 的 ε 时微小浮点误差会改变标量更新。SFT 非区域分支缺统一的更新前总损失有限性检查。|按组记录实际更新量，增加归约后、更新前的有限性门禁，标量 ε 做独立消融。|

### OPT-01　短训练的 Muon 衰减

`runs/4060.yaml:5–16` 与 `runs/4060.sh:39,379–387` 给出 V=32,768、深度 2、宽度 256、head_dim=64、T=B=512、20 次更新、预热 2 次。没有显式覆盖 Muon 衰减，故沿用 `scripts/training_cli.py:156–167` 的 0.28。BASE 先用同一宽深比构建 D12 MHA 参考模型，取 Transformer 矩阵加输出头的参数量，乘以目标数据比例得到 D_ref。该执行路径中 N_ref=390,070,272，D_ref=4,680,843,264。

令 B 为全局每次更新的名义 token 数，N 为计划更新数，s=√(B/524288)，r=√max(1, 矩阵行数/列数)，m(t) 为学习率倍率，c(t)=(1+cos(πt/N))/2。新 BASE 的实际计算为

~~~text
η(t) = matrix_lr × s × m(t) × r
λ(t) = weight_decay × s × D_ref / (B × N) × c(t)
η(t)λ(t) = matrix_lr × weight_decay × D_ref / (524288 × N) × r × m(t) × c(t)
P' = P − ηG − ηλ P × 1[G × P ≥ 0]
~~~

由此可见，在固定 N 和参考模型时，单改 B 并不能消除这个问题。衰减掩码包含零。当 G 为零，ηλ=1 会抹掉原参数，大于 1 会翻号，大于 2 会同时增大绝对值。`nanochat/optim.py:373–382` 只检查有限、非负与可表示范围。矩阵形状放大位于 `_muon_effective_lr:345–346` 和 `_compute_muon:711`，日志里的组 LR 还没有乘 r。训练入口的依据为 `scripts/base_train.py:551–600,911–950,1128–1152,1737–1745`，实际写回在 `nanochat/optim.py:207–211`。

**实测**　WSL CPU，FP32，SDPA，seed 42，单文档 `x=arange(512)[None,:]`、`y=x+1`、文档号全 0，重置位置。使用原始 BASE 调度代码、真实 GPT 前后向和 `MuonAdamW.step`，固定同批检查第一层 `mlp.c_fc.weight`，形状为 1024×256。此探针直接调用模型与优化器，未模拟语料学习效果。

|更新序号|ηλ|损失（更新前）|全局梯度范数|本层梯度范数|权重 Frobenius 范数变化|翻号占比|
|---|---:|---:|---:|---:|---|---:|
|1|2.499840|10.396825|0.707107|0|12.8132 → 19.2178|100%|
|2|4.968903|10.348633|0.707485|1.751×10⁻⁶|19.2178 → 58.6760|54.25%|
|3|4.877329|10.251335|0.928820|2.230×10⁻⁵|58.6760 → 132.0076|35.88%|

首步 λ=3999.744。即使看到有限、持续下降的损失和正常的全局梯度，仍会发生错误更新。另一组 D20、标准宽深比、V=32,768、B=2,048、N=2 的形状与调度探针得到方阵首步 ηλ=7.056。实际给 4×4 全 1 矩阵设置零梯度，调用同一优化器后值为 −6.05599976。不能把此结论外推为所有长训练均失效。

**建议**　对计划内每组的实际 ηλ 做上界或逐步预检，检查 `lr_phases` 自定义峰值、矩阵行列比及首末步。ηλ<1 只是防止衰减自身翻号的最低条件，仍需检查累计收缩。为短冒烟测试显式选 `--weight-decay=0`，它只影响 Muon。正式训练按同模型同 token 预算比较稳定性、验证 BPB、参数及更新范数后再定衰减，不建议把任意上限静默套到历史检查点。

### OPT-02　融合 CE 改写了本地 qwen4 配置的训练目标

`nanochat/gpt.py:162–164,514–521` 初始化时给 `qwen4` 关掉带软截断的融合 CE，并保留原始 logits。BASE 在 `scripts/base_train.py:877` 调用 `nanochat/gpu_profiles/runtime.py:7–24`，经 `policy.py:8–30` 解析，`loss.py:4–14` 只按开关与 Triton 可用性重写模型标志，未检查文本配置。例见 `gpu_4060.py:3–8`。训练时 `GPT._training_loss:809–819` 直接向 Triton 传投影，`nanochat/training_routes/softcap_ce.py:14–23,35–48` 在两种词表规模下均使用 15·tanh(z/15)。评测时回到普通投影。此处 `qwen4` 指本仓库的可选算子配置，不涉及外部模型的内部实现。

**真实 CUDA 可控实验**　RTX 4060 Ti，PyTorch 2.9.1+cu128，WSL Python 3.12.3，FP32，SDPA。用 `base_parser → preview_model → runtime.configure` 建立 4 层、宽 32、V=32 的模型，禁用 CUDA Graph、投影与 RMSNorm 编译，保留 4060 配置的融合 CE。首个隐藏向量取单位向量 e₀，LM Head 第一列设为 [20,10,0,…]，其余为零，标签为 1。同一设备实际调用 `_training_loss` 与 `autograd.grad`。

|路径|交叉熵|对第一个隐藏分量的导数|
|---|---:|---:|
|训练，融合开启|4.32259893|−1.72096241|
|评测，模型标准投影|10.00004578|+9.99954605|
|训练，显式关闭融合|10.00004578|未另测|

普通 CE 在原值和软截断值上分别复现这两种损失。这已超出舍入差异。回归应覆盖这两种词表内核、`ignore_index=-1`、`none/sum/mean`、分块和 MTP 目标。

**真实 BASE 入口对照**　使用隔离快照和同一份本地测试数据、Tokenizer，独立输出目录各跑 1 步。下面的 `$ROOT` 内有测试 tokenizer，`$DATA` 指向含 train、val 的本地 Parquet 目录。第二次追加 `--fused-ce=off` 并使用另一空输出目录。停用 Dynamo 便于隔离问题，显式 Triton CE 仍实际启用。

~~~bash
NANOCHAT_BASE_DIR="$ROOT" OMP_NUM_THREADS=1 TORCH_COMPILE_DISABLE=1 \
python -B -m scripts.base_train --device-type=cuda --compute-dtype=float32 --strict-fp32 \
  --text-profile=qwen4 --cuda-graph=off --compile-projection=off --compile-rmsnorm=off \
  --depth=4 --aspect-ratio=8 --head-dim=8 --max-seq-len=32 --device-batch-size=1 \
  --qsa-budget=8 --qsa-index-dim=8 --qsa-rope-dim=4 --num-iterations=1 \
  --total-batch-size=32 --dataset-path="$DATA" --eval-every=-1 --core-metric-every=-1 \
  --sample-every=-1 --weight-decay=0 --no-prefetch --model-tag=qc
~~~

两次均完成更新和保存，V=32,768，日志确认 SDPA 及融合开关分别为 on、off。损失显示值同为 10.401413，检查点中 54 个张量有 36 个逐位不同，`lm_head.weight` 最大绝对差 2.40318×10⁻⁵。逐位差异可能包含浮点归约误差。上述固定 logits 的实验单独证明了目标改变。两次运行都没有稳态吞吐样本。

### OPT-03 与 OPT-07　跨阶段的参数组契约

- `nanochat/training_routes/architecture.py:27` 暴露 `--mtp-attention`。`scripts/model_scale.py:17–18` 也会给指定 MTP 的 `qwen4` 建专用层。`scripts/base_train.py:819–824,868–869` 仅按预测深度启用目标。`GPT.__init__:179` 建层，`setup_optimizer:436–437` 无条件把该层纳入矩阵组，`GPT.forward:785–793` 仅在预测深度非零时调用 `training_routes/mtp.py:60–80`。不使用该层就会在 `optim.py:384–406` 触发缺梯度拒绝。
- 复核参数为 `--depth=2 --aspect-ratio=32 --head-dim=32 --max-seq-len=16 --mtp-attention`，V=256、CPU FP32、seed 42、x=0..15、y=x+1。设深度 0、1、0 分别前后向并尝试更新。损失为 5.54256、6.06246、4.87615。两次深度 0 的 `mtp_layer.input/qkv/output/ffn.c_fc/ffn.c_proj` 均无梯度，深度 1 正常，梯度范数为 2.00506。`scripts/chat_sft.py:2054–2059` 与 `scripts/chat_rl.py:856` 都未传 MTP 目标。此转阶段风险由相同前向和优化器复现，未逐个执行全部迁移 CLI。共享最后 FFN 的 MTP 没有这五个专用参数。
- `scripts/training_cli.py:231` 默认加载 BASE 优化器。`scripts/chat_sft.py:479–508,513–542` 以默认 5 步和 whole 重建组，再按位置继承峰值并热载矩，仅允许 Muon 精度改变。`optim.py:496–535` 会拒绝不同 `ns_steps` 和 `block_rows`。如果非默认拆分改变组数，可能在继承峰值时更早失败。不要关闭缺梯度检查或一律补零，补零仍会触发历史动量和衰减。对迁移明确列出冻结项、剩余组名和新旧矩的对应关系。
- 在同一小 GPT 上用 8 步组的 `state_dict` 调用 SFT 所用的 `load_state_dict(...,allow_muon_precision_change=True)`，CPU 实测第 5 组报 `ns_steps mismatch: checkpoint=8, current=5`。显式 `--load-optimizer=0` 会放弃原矩，不能当作精确续训。不同组拓扑仍需解决峰值映射。

## 二、优化器与学习率

### 主路径的实际参数组

`scripts/base_train.py:940–950` 覆盖 `GPT.setup_optimizer` 的 Python 默认值。下表为新 BASE 的峰值，u=√(768/实际宽度)，s 和 r 如前。除特别标注外，实际逐步 LR 均需乘调度倍率。标准 RMSNorm 无可学习仿射项，未遗漏单独的归一化权重组。

|参数|更新器|峰值 LR|一阶、二阶系数|衰减|
|---|---|---|---|---|
|LM Head|AdamW|0.008·s·u|0.8，0.96|0.01|
|词嵌入、可选 PLE 查表与 n-gram 表|AdamW|0.3·s·u|0.8，0.995|0.001|
|resid_lambdas|AdamW|0.005·s|0.8，0.95|0.05|
|x0_lambdas|AdamW|0.5·s|0.96，0.95|0|
|可训练的 Smear 门矩阵、Smear 与 Backout 标量|AdamW|0.2·s|0.8，0.95|0|
|其余 Block 投影、可选流读出及 MTP 投影|Muon 变体|0.02·s·r|初始组 0.95，BASE 首步改为 0.85，二阶 0.9|缩放后余弦退火，见 OPT-01|

参数来源为 `nanochat/gpt.py:424–512`，查表等按语义分配，矩阵按形状及 GDN 拆分边界聚合，专家并行再分离本地持有的矩阵。上表仅列启用时的组。空组过滤、冻结参数及可选分支会影响组序，不能假定第 k 组永远代表同一参数。除 BASE 以外需重新核查调用者。

**AdamW**　`nanochat/optim.py:27–67,637–680` 的步骤为解耦衰减、m 与 v 的线性插值、分别除以 1−βᵗ、对校正二阶矩开方再加 ε=10⁻¹⁰、更新和按存储类型写回。使用 FP32 临时量，非 FP32 持久状态有二次量化。CPU 使用非编译版本，CUDA 装饰器允许图分段，不保证整个优化器恰好生成一个 kernel。WSL CPU 对 10×4 FP32 参数给出 8 次相同随机梯度，与 `torch.optim.AdamW` 对照，LR=0.004、β=(0.8,0.96)、WD=0.01、ε=10⁻¹⁰。最终参数最大绝对差 0，一阶矩 5.96×10⁻⁸，二阶矩 2.38×10⁻⁷。可保留解耦衰减与偏差校正。[AdamW 原论文](https://arxiv.org/abs/1711.05101)及 [PyTorch 2.9 AdamW 文档](https://docs.pytorch.org/docs/2.9/generated/torch.optim.AdamW.html)给出了对照定义。

**Muon**　`optim.py:104–211,682–749` 实现一阶插值与 Nesterov 方向、行范数均衡、归一化后按高宽选择较小 Gram 矩阵、Polar Express 五次多项式迭代、Frobenius 范数复原、按行或列的二阶缩放、再归一化以及按符号施加衰减。可选 1–5 次或独立 8 次系数。默认 whole，GDN 可按 projection/head 分块。这里的 `ns_steps` 控制的是多项式迭代，不能视为精确 SVD 或对标准 Newton–Schulz 的逐字复现。可参考 [Polar Express](https://arxiv.org/abs/2505.16932) 和 [Muon 大规模训练报告](https://arxiv.org/abs/2502.16982)，论文支持验证更新尺度与衰减的必要性，不能证明本仓库的组合和缩放常数最优。

**独立数值复核**　CPU，seed=123，高、宽矩阵各一组，32×16、16×32，各执行 5 和 8 次。FP64 参考逐个奇异值应用 `s ← a·s + b·s³ + c·s⁵` 并重组，与 FP32 矩阵迭代路径比较，其余一阶动量、均衡、归一化、分解二阶矩、带符号衰减公式分别重算。首步使用 LR=0.02、动量 0.95、β₂=0.9、WD=0.28。四例参数最大绝对差为 1.28×10⁻⁷ 以内，一阶矩 4.48×10⁻⁸ 以内，二阶矩 2.27×10⁻⁸ 以内。此参考共享系数表，不验证系数最优性、极病态矩阵、多步或 BF16 编译数值。另有 `tests/test_muon_gdn.py:12–57` 检查系数、迭代次数、Gram 形状和分块恢复。

**其他路径**　`scripts/stage_train.py:465` 和 `nanochat/training_routes/stage_optimizer.py:5–47` 为 CPT、DPO、蒸馏、RLVR 创建单组 PyTorch AdamW，或同步 CPU FP32 主副本版本。默认 β=(0.9,0.999)、ε=10⁻⁸、WD=0.01 随 PyTorch 2.9 默认值，所有可训练参数同组，包括门与标量。可保留普通 AdamW 作为后训练对照，先显式记录默认值，再独立比较是否对标量和查表免衰减。若引入多组，`stage_train.py:640` 当前只写第 0 组，须同时调整。奖励头在 `scripts/reward_train.py:91–99` 使用 0.01，索引器在 `scripts/indexer_train.py:42,129,206–223` 使用 1e-4。外部模型分支 `scripts/qwen_train.py:145–146,193–207` 另有 CUDA fused AdamW 与 KD 受控调度。主干未发现独立 Adam、Adafactor、Lion 或 Schedule-Free 切换入口。建议先保留两种已有更新器，避免为接口数量新增未经对照的方法。

### 调度、批量和恢复语义

|阶段|调度与终点|保存与恢复、风险|
|---|---|---|
|BASE|`training_routes/decay.py:4–35` 实现线性预热、稳定段、linear/cosine/sqrt 下降。默认 40 步、下降占 0.65、末次倍率 0.05。下降长度取整并限制范围，预热裁到剩余步数。正下降比例且仅 1 步时用末值。将预热和下降都设 0 可恒定。|`scripts/base_train.py:318–370,924–965,1566–1595` 保存峰值、总步数、批量、端点版本与衰减系数，恢复时拒绝冲突。调度由已完成步数重算，无需单独的 scheduler 文件。旧端点逻辑保留。|
|BASE 自定义|`scripts/training_cli.py:17–42` 要求自定义点从 0 到 1 严格递增，分段线性插值，`step/max(1,N−1)`。覆盖标准曲线。自定义单步用首点。|仅覆盖 LR。动量仍依赖 warmdown_ratio，WD 仍余弦退火。`final_lr_frac` 允许大于 1，因此常说的峰值可被超越。|
|BASE 动量与 WD|`base_train.py:1137–1152` 前 400 步动量从 0.85 朝 0.97 增长，此分支优先。之后才平稳或朝 0.90 下降。WD 使用 t/N，t 从 0 到 N−1。|短计划不会完整经历动量下降。最后更新的 WD 通常大于 0。代码注释的极限端点不等于最后一次实际值。|
|SFT|`chat_sft.py:478–554,806–832,1154–1157,2024–2035` 默认继承 BASE 组峰值后乘 0.8，显式指定的嵌入和矩阵 LR 绕过 BASE 批量缩放。新 SFT 两类 WD 默认 0，动量 300 步从 0.85 升至 0.95。|按成功 step/N 或已提交样本/获准样本数取进度。默认预热比 0、下降比 0.5、末端 0。固定 N=4 实际倍率 [1,1,1,0.5]。开启预热的第一步用 ε=1e-8 修正，可能非常小。`chat_sft_core.py:173–198` 和 `chat_sft.py:1058–1094` 检查各 rank 峰值。|
|CPT / DPO / 蒸馏 / RLVR|`scripts/stage_train.py:102,624–641` 默认 LR=1e-5，预热 max(1,ceil(5%·N)) 步，下降到峰值 10%，可选 linear/cosine/sqrt。仅 1 步时用峰值。|从 completed+1 重算，`stage_train.py:478–503,586–609` 随优化器保存和恢复采样、CPU、CUDA 状态。多轮策略更新在 `training_routes/policy.py:201–256` 内执行前 E−1 次，外层再执行一次，每组 rollout 共 E 次，共享一次调度推进。要分别报告 rollout 和 optimizer.step 次数。|
|`chat_rl`|`scripts/chat_rl.py:114–120,366–400,482–507,921–964` 设嵌入、输出、矩阵基础值 0.2、0.004、0.02，标量用建组默认值，统一乘 0.05，逐次再乘 1−成功更新数/计划尝试数。Muon WD=0，AdamW 仍为各组默认。|无信号窗口消耗尝试数，不消耗成功步。N 次全部成功时末次倍率 1/N。跳过后更高。恢复同时绑定尝试游标和成功更新数。|

名义预算按 token 或 FLOPs 给出后转换为整数步。`scripts/base_train.py:603–619` 依次优先显式次数、估算 FLOPs、参数数据比例，后两者向下取整，不足一步拒绝。该逻辑不会按实时有效监督数自适应调速。未见原生逆平方根或独立的基于有效 token 计数的调度器。当前 WSD 类曲线可以保留。更换全局 B 后 s 随 √B 变动，累积长度本身不触发额外 LR 步；同 B 改分批仍可能改变浮点顺序。默认比例和所有组的具体峰值只适合作为可复现的基准，不能据论文断言最优。新实验固定架构、数据顺序与有效监督预算，对预热、各组峰值、梯度裁剪和衰减逐项消融。每次同时观察更新/权重比、验证 BPB、异常窗口率和最终续训一致性。

## 三、精度链路

**BF16 不适合无条件覆盖整条训练链。** BF16 指数位使其动态范围接近 FP32，但在 1 附近向上的间距为 2⁻⁷。相对已有权重、累计梯度或运行矩过小的增量可被舍弃。FP16 的指数范围更窄，缩放可减少小梯度下溢，缩放过大和极端值仍可能溢出。BF16 保留主权重低位的问题与 FP16 下溢问题需要分别处理。参考 [混合精度训练](https://arxiv.org/abs/1710.03740)、[PyTorch AMP](https://docs.pytorch.org/docs/2.9/amp.html) 和 [数值精度说明](https://docs.pytorch.org/docs/2.9/notes/numerical_accuracy.html)。

|位置|实际执行与存储|判断和建议|
|---|---|---|
|设备、FP32、TF32|`nanochat/common.py:84–146` CPU auto 选 FP32，CUDA auto 在 SM≥8.0 且未严格模式时选 BF16，普通 CUDA 允许 TF32，严格 FP32 禁止。|TF32 是允许使用的计算路径，不是一种持久参数或检查点类型。基准用 `--compute-dtype=float32 --strict-fp32`。Stage 只给 FP32/BF16 选项，CUDA FP32 默认仍可能用 TF32。|
|权重、激活与前向|`attention_common.py:10–15` 手动将 Linear 权重转换为输入类型，持久矩阵通常 FP32。`gpt.py:359–365,682` BF16 新模型的 A 模式将 wte 和可选 n-gram 权重转 BF16，C 保留 FP32 后转激活。FP16 不主动降嵌入存储。|主线采用显式混合精度，未统一包裹 autocast。普通 FP32 参数就承担主权重作用。建议稳定性基线用 C。A 需评估更新覆盖率。B 仅允许历史配置，见 `model_config.py:165–167,243`。|
|RMSNorm、RoPE、Attention、Softmax|`gpt.py:55,378–391` 旋转表先 FP32 生成后转计算类型。RMSNorm 与 Q/K Norm 调用 `F.rms_norm` 未显式约束内部归约，见 `attention_common.py:91–109`。注意力交给 SDPA、FA 或其他分支。|建议 FP32 归约、减最大值后再取指数，输出可回 BF16。实际中间精度、舍入和确定性依后端变化，不能凭输入 dtype 证明。参考 [SDPA 后端语义](https://docs.pytorch.org/docs/2.9/generated/torch.nn.functional.scaled_dot_product_attention.html)。无独立 LayerNorm 融合要求。|
|输出与损失|`gpt.py:514–521,809–819` 原生投影后上转 FP32，软截断后 CE。qwen4 普通分支保持原类型，需单独评估低精度归约。融合 CE 用 FP32 稳定指数、FP32 中间梯度，反传缩放后再转原类型。BASE 跨微批日志总和为 FP64，计数 int64。|在未截断配置下优先保证目标一致，明确把普通 CE/对数概率归约升到 FP32。分块和融合不改变忽略标签及其分母。|
|梯度、累积和通信|一般与叶参数同类型。A 的 BF16 嵌入可产生 BF16 梯度并在低精度原地累加。混合优化器按原类型归约，范数转 FP32。Gloo 先 SUM 后除进程数。|优先用 FP32 主权重、累积和敏感归约。FP32 范数平方也可能溢出，当前拒绝非有限结果。BF16 范围较大仍不保障小梯度可见。|
|矩与参数更新|`optim.py:48–67,652–675,694–722` AdamW 内部 FP32，A 的持久矩默认随参数类型，C 的嵌入为 FP32；历史 B 保留 FP32 矩。Muon 一、二阶缓存按矩阵类型，BF16 计算可将正交化中间量降精度。|建议 m、v 和长期累计量 FP32，避免 β₂ 接近 1 时新贡献反复丢失。二阶矩平方还放大上溢与小量下溢风险。CPUAdamW 的 FP32 主副本可以跨步累积，不能让每步 BF16 模型都立刻变化。|
|AMP、GradScaler|`scripts/base_train.py:952–965,1729–1765,1878–1907` 和 `chat_sft.py:545–548,2043–2115` 仅 FP16 用 GradScaler，先对整窗缩放反传、反缩放、跨 rank 汇总溢出，再决定更新或重试。chat_rl 显式拒绝 FP16，Stage 只提供 FP32/BF16。|保持该顺序。BASE 重建数据窗口并恢复 CPU/CUDA RNG。SFT 重用已打包窗口，重试代码未显式重置 dropout RNG。应增加启用 dropout 并触发溢出的同轨迹实验。|
|FP8|`scripts/base_train.py:815–830,1442,1489,1520` 选配，专家分发受限。`gpu_profiles/fp8.py:8–23,26–69` 选择输入输出至少 128、可被 16 整除的 Linear，预检后训练，评测切回普通 Linear。`fp8.py:83–108,176–263` E4M3 输入与权重，E5M2 反向梯度，tensorwise 动态缩放，三个 GEMM，前向 fast accumulation，反向关闭。|仅部分 GEMM 使用 FP8。参数、持久梯度和状态不会因此全部变成 FP8。检查饱和、零率、scale、梯度与参数差。未核准 FP8 长训收益。[FP8 格式论文](https://arxiv.org/abs/2209.05433)|
|INT8、INT4 与 MX|`nanochat/qwen_inference.py:22–42,106–114` 有 INT8 与低位推理路径，`qwen_runtime.py:243` 有外部 4-bit 模型加载。`mx_quant.py:48–118` 为 MXFP4 权重与 MXFP8 激活的 FFN 模拟、直通梯度及打包推理。|未发现原生 BASE 的全 INT8/INT4 梯度、矩或训练检查点路径。4 位浮点、NF4 和整数 INT4 有不同编码。先做导出、回读和评测，避免将它们混称为原生低位训练。|
|Checkpoint|`checkpoint_manager.py:235–284,776–855` 保存实际模型权重，加载 FP32 会把存储的 BF16/FP16 转 FP32。其他路径按张量类型绑定。优化器 rank 文件独立，`stage_optimizer.py:30–41` 保存所需的 CPU 主副本。|上转无法恢复已丢失的信息。转阶段时核对实际叶参数和状态 dtype，尤其从 FP32 转 BF16 与从 BF16 转 FP16。|

**OPT-05 的小更新对照**　WSL CPU 直接用 GPT 张量执行 BF16 算子，绕开不允许 CPU BF16 的正式 CLI 精度策略，因此仅说明量化机制。seed 42、2 层、宽 64、V=256、GQA 2/1、T=16，输入 0..15，标签加 1。用普通 Stage AdamW，LR=1e-5，裁剪上限 1，损失 5.543412，裁剪前范数 1.995812。BF16 嵌入 1,024 个非零梯度分量只有 3 个可见变化，输出头 16,384 个分量变化。仅将嵌入存储升到 FP32 后 1,024 个全变。CPUAdamW 仍只见 3 个 BF16 变化，但 FP32 主副本最大增量 1.0252×10⁻⁵。默认 Stage FP32 会把来源低精度权重上转，风险集中于显式 BF16 且来源权重已是 BF16 的组合。

## 四、梯度、稳定性与分布式

若每设备每微批有 b 行，长度 T，共 W 个进程，累计 A 个微批，则每进程每微批为 bT 个名义位置，全局每次更新 B=bTWA，必须整除，见 `nanochat/training_config.py:68–90`。全局实际监督量 M 是所有微批、所有 rank 的非忽略目标数，可小于 B。权重不等时分母应为所有有效目标权重之和。

|路径|真实分母与归约方式|零信号与提交策略|
|---|---|---|
|BASE|`scripts/base_train.py:1733–1745,1799–1821,1847–1879` 先按各 rank 名义位置 B/W 对 CE 总和反传，再用 B/M 修正梯度，优化器按 W 平均，得到全局有效标签均值。|拒绝非有限总损失、M=0 和数据侧计数不一致。溢出按窗口重试，成功后才增加 step。额外 MTP 与路由惩罚会进入目标，日志损失不再是纯 NTP CE。|
|SFT|`chat_sft.py:1997–2041,2051–2077` 普通窗口用 W/M，最后一个短窗口不再除固定 A。区域监督按跨 rank 计数求归一化系数，再按 token 加权。|M=0 的窗口跳过，固定步模式有重试上限。区域分支检查总 CE，普通分支的汇总在 optimizer.step 之后，见 2082–2155。建议将普通和区域的总损失有限检查前移并在所有进程同步。|
|CPT、蒸馏、DPO|`stage_train.py:393–394,690–702,720–741` 每个示例均值乘本例权重/全局总权重，`StageGroup` 做 SUM。CPT、蒸馏按有效 token，DPO 每对权重 1。见 `training_routes/objectives.py:8–38`。|每条损失做全局有限检查。标签有效性依赖前置编码，建议在除法前也显式检查总权重正且有限。|
|RLVR|简单版按 W×本 rank 示例数缩放组目标，常数奖励全局无信号时拒绝。进阶版按 token 或有效组×组大小归一化，见 `stage_train.py:654–688` 及 `training_routes/policy.py:179–256`。|多轮策略的中间 epoch 与外层各自执行梯度归约和裁剪。单个进程策略损失非有限时在本地抛错，仍需验证对端终止行为。|
|`chat_rl`|`chat_rl.py:845–869,877–883,921–965` 对有奖励差异的样本反传，统一按 W/全局采样目标数缩放。无差异组占分母，对分子贡献零。|无信号清空梯度，单个无局部目标的 rank 在全局有信号时补零参加归约。应同时看 mixed_target_fraction 和成功更新次数。|

**累积等价性与 OPT-09**　CPU FP32，seed 42，2 层、宽 64、C 模式、序列长度 16、B=32、GQA 2/1。输入 `arange(32).reshape(2,16)`，标签加一，第一行仅首个有效，第二行全有效。将整体与逐行两次反传对照，两者先按 32 归一再乘 32/17，使用 BASE 批量缩放、峰值倍率 1、Muon 动量 0.85、矩阵 WD=0。归一化损失 5.54740381 和 5.54740370，范数 1.93624020 和 1.93623996，梯度最大绝对差 2.2352×10⁻⁸，更新后最大参数差 4.7095×10⁻⁴，出现在 `x0_lambdas`。首步 AdamW 近似按 g/(|g|+ε) 更新，标量梯度约 10⁻¹⁰，容易放大误差。仅将小参数组 ε 改为 10⁻⁸、10⁻⁶ 的内存对照，最大差降至 1.0445×10⁻⁴、1.1772×10⁻⁶。三组首步后同批损失都约 5.53317642。此结果支持做多步消融，尚不足以将任一 ε 指定为全局新默认值。

### 分片、同步与异常

- `nanochat/optim.py:348–406,591–635,752–807` 在通信前投票拒绝缺梯度或不合法组。小于 1,024 元素的 AdamW 梯度 AllReduce，较大参数按首维 ReduceScatter，要求首维整除 W。Muon 对同形矩阵堆叠并补齐，按矩阵分片。普通 Gloo 路径 SUM 后再除 W，其他后端请求 AVG。专家本地组将反向 All-to-All 已累加的梯度再除 W。
- `optim.py:429–477` 等归约结束再计算范数，复制的小参数只由 rank 0 计入平方和，其他 rank 仍参与有限检查与缩放，填充矩阵不参与。FP32 平方和可能溢出并被拒绝，安全停止优于悄然零更新。BASE 和 SFT 默认 `max_grad_norm=None`，只监测。Stage 默认裁到 1.0，专家组另在 `training_routes/parallel.py:165–183` 对私有分片平方和做全局归约。先记录范数分布与裁剪率，再为 BASE/SFT 定阈值。
- `optim.py:637–750` 在各 rank 更新自己的 AdamW 切片、Muon 动量及分解的二阶矩，再 AllGather 和回写。参数总体仍复制，不能等同完整参数分片。必须验证混合小参数、非整组矩阵、专家、一次中断和二次恢复下的完整参数与矩，**真实多卡 NCCL 未验证**。
- **OPT-06 实测**　`nanochat/training_routes/parallel.py:49–57` 对每一参数先本地检查再立即 AllReduce。两进程 Gloo，超时 3 秒，单个 4×4 无偏置 Linear，rank 0 的 grad=None，rank 1 为全 1。混合优化器两端分别收到缺梯度和对端预检失败的 ValueError。Stage 路径 rank 0 报 `Missing stage gradient` 并销毁进程组，rank 1 报 `Connection closed by peer`。已证实不一致失败，未断言真实 NCCL 一定死锁。建议合并故障投票，并给每个 rank 记录阶段、组与参数名。

### 续训、状态损坏与异常检测

**OPT-04 实测**　对初值 1 的单参数 AdamW，LR=0.01、β=(0.8,0.95)、WD=0.01、ε=1e-10，第一步梯度 1，深复制内存状态后分别注入错误，再用全新优化器加载、以相同梯度执行下一步。测试没有更改任何磁盘检查点。

|内存状态|加载后再更新|诊断|
|---|---|---|
|正常|step=2，权重 0.979801|范数 1|
|exp_avg=NaN|step=2，权重 NaN|范数仍为 1|
|删除整个参数状态|step=1，权重 0.979801|本例恒定梯度掩盖了计数重置|
|step=−1|step=0，权重 NaN|偏差校正分母为零|

`nanochat/checkpoint_manager.py:104–153,235–284,552–578` 有文件清单、哈希和身份约束。但完整写出的非法数值也可有正确哈希。`optim.py:496–589` 校验组、布局、部分 dtype 及张量形状，允许缺失状态，未全面核验有限性、矩语义及 step。建议在精确恢复模式要求所有应有的状态齐全，对历史兼容与新阶段热启动另列规则，明确排除首步前、冻结参数、Muon 每组只在首参数持有矩等合法例外。

- BASE 在 `base_train.py:1363–1376,1554–1641` 记录和恢复 rank 级 PyTorch RNG、AMP 及进度。SFT 在 `chat_sft.py:1427,1532–1599,1906–1910` 保存窗口边界并在恢复后首个实际窗口前设置 RNG。Stage 在 `stage_train.py:484–503,604–609` 保存自有采样器、CPU、所在设备状态。多设备 FFN 切分涉及其他设备，未证明所有随机源均可逐位恢复。种子相同亦不保证不同注意力后端、Embedding 累加顺序或编译配置逐位相同。
- `nanochat/update_diagnostics.py:8–41` 每组只抽第一个参数前 1,024 个数。BASE 每 100 步、SFT 每 10 步，见 `base_train.py:1900–1930` 与 `chat_sft.py:2109–2134`。只对非有限抽样触发中止，无法保证其他张量正常，亦未把异常零更新与合法冻结区分开。建议首步、保存前及恢复首步增加完整检查，常规步轮换抽样并记录零更新比例。
- `base_train.py:2006–2008`、`chat_sft.py:1165–1168` 的 EMA 用于损失平滑。未见主干使用独立的模型 EMA 副本。一般 BASE 路径尚无统一的有限 loss spike、持续梯度消失或验证发散后自动回退策略。选配 `training_routes/continual.py:242–312` 可混入回放梯度、保存更新前副本、评估保留能力并降低 LR 重试，代价包含整模型、矩及梯度序列化。只为需要回放或遗忘约束的训练启用。

## 五、算子、显存与异步执行

|能力|当前真实路径|取舍和验证边界|
|---|---|---|
|编译优化器、图编译|`optim.py:27,135,667–675,713–723` 与 `scripts/base_train.py:889–895`。CPU 优化器解包执行，CUDA 模型按条件编译。|已接入，不保证每次融合，需看 profiler 的实际图、重编译和内核。|
|RMSNorm、RoPE、注意力|`gpu_profiles/execution.py:7–28` 按开关安装投影和 Norm，`rmsnorm.py:6–16` 编译普通 RMSNorm。`attention_common.py:18–23,33–65` 区分 packed FA2、分段 FA2、普通 attention 与缓存；`attention/fa2_train.py:18–87` 有约束及合并反向。|有条件融合执行。没有证据表明所有路径都启用专用 fused RoPE、LayerNorm 或固定 Memory Efficient Attention 内核。SDPA 为分发接口。先验证因果、文档边界和反向，再做性能定论。|
|融合 CE、稀疏 LM Head、分块损失|`gpt.py:523–567,795–819` 稀疏投影超过容量走密集路径，已验证上游容量时直接选择。分块在 `training_routes/chunked_loss.py:6–26` 重算投影。融合 CE 保留 FP32 全块梯度。|稀疏适合监督密度低的 SFT，分块可压低峰值，重算增加开销。融合 CE 与强制稀疏不能叠加，且有 OPT-02。不可据融合名称认定显存一定减少。|
|激活重计算|`training_routes/recompute.py:5–25` 提供 off、block、alternate、mlp，使用非重入 checkpoint，见 `gpt.py:128,741–748`。|有按层/MLP 选择的重计算。共享状态、推理缓存和图捕获下有额外限制，未证明支持任意算子级 selective checkpoint 策略。|
|BASE CUDA Graph|`gpu_profiles/graph.py:22–44,61–152` 排除多 rank、FP8、持续训练及不兼容混合路径。预热 3 次，捕获前后向，固定梯度缓冲，重放前处理已有梯度，返回 clone，优化器在图外。|单卡可达。强制策略遇到形状或 packed offsets 容量增加会拒绝，见 116–124。若 profile 默认开启图，即使用户仅要求多卡或 FP8 也可能被拒绝。应在启动计划阶段给出完整兼容矩阵。|
|后训练图|`gpu_profiles/stage_graph.py:7–29` 单设备训练调用 `torch.compile(mode="reduce-overhead")`，评估与缓存绕过。|只证明调用策略，未证明所有形状均真实捕获与重放。|
|H2D、预取与生命周期|`nanochat/prefetch.py:202–255` 和 `stage_prefetch.py:92–113` 在专用流用新 pinned tensor 非阻塞复制，消费流等待、`record_stream`。普通数据路径见 `dataloader.py:1447–1455`。|静态依赖成立。仍需长时压测多微批、紧张内存、提前中断及图复用。不要把 CPU 环形队列通过当作 CUDA 时序验证。|
|同步与测量|`optim.py:401–403,465`、`base_train.py:1853–1857` 读取归约结果，`chat_sft.py:2157` 同步。|部分同步是更新前的决策边界。先量化暴露在关键路径的时间，再合并统计传输或移动日志。不能为异步效果删除有限性或多进程错误门禁。|

**性能状态**　未改实现，无可发布的改造前后吞吐、有效 token/s、稳态耗时、CPU/GPU 利用率或显存改善百分比。OPT-02 单步两版均报 CUDA 峰值 allocated 57.42 MiB、reserved 84.00 MiB，预热不足，禁止据此排序。后续按相同权重、种子、数据指纹、序列、B、掩码、dtype、后端及固定步数，在预热后用 CUDA Event 与端到端计时同时记录，分别测输入吞吐、有效监督吞吐、峰值显存及首步编译。先验损失、全梯度、矩、参数和恢复，再决定是否启用加速。

## 六、专项执行清单与放行标准

CPU 定向测试使用 WSL Python 3.10.20，PyTorch 2.9.1+cu128，限制单线程并隐藏 CUDA。运行如下命令，共 91 项，84 通过、7 跳过、0 失败，耗时 12.30 秒。跳过项需要 CUDA。与总报告中的其他测试选择可能重叠，不能相加。

~~~bash
CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
~/.venvs/nanochat-copy-cu128/bin/python -B -m pytest -p no:cacheprovider -q --disable-warnings \
  tests/test_optimizer_gradient_policy.py tests/test_embedding_precision_optimizer.py \
  tests/test_training_stability.py tests/test_precision_policy.py tests/test_training_config.py
~~~

该组包含梯度异常、无效组、两 rank Gloo、状态精度与形状、FP32 裁剪、批量和 LR 端点等。真实 CUDA 入口、可控梯度及手工故障注入结果分别列于前文，不属于这 91 项。上述测试未覆盖或不足以证明专用 MTP 跨阶段迁移、所有配置的融合等价性、两次以上中断、并发发布与回滚、NCCL 跨卡数值、FP16 溢出重试下的完整随机轨迹、长期 FP8 训练和各种图重放边界。

**初审建议的放行顺序**　先关闭或拒绝三个 P0 组合，并以原失败输入作为固定回归。随后完成 P1 的状态、低精度与多进程验收。保留 AdamW 公式、BASE 有效目标归一化、原有固定调度端点版本和可选重计算。最后才做优化器变体、内核与吞吐实验。

## 七、授权修复与回归

修改前复核了上列文件哈希。修复目标是消除已复现的反向更新与损失差异，保留原有正常训练和精确续训的语义。风险集中在旧检查点的衰减系数、热启动矩阵顺序及分片所有权、量化后的小步长和各 rank 的通信顺序。按原失败样例、CPU 参数更新、真实 CUDA 损失与梯度、双进程故障注入及 BASE → SFT → 中断恢复的顺序复验。

|编号|实现改动与执行结果|明确保留的限制|
|---|---|---|
|OPT-01|`nanochat/training_routes/decay.py::safe_muon_decay` 用实际组初始 LR、矩阵高宽比和调度倍率上界检查衰减。新计划若仅因 D_ref/D 放大而不安全，`scripts/base_train.py` 明确打印警告，保留批量缩放，另存 `effective_muon_decay`。旧字段 `weight_decay_scaled` 仍表示原公式值。`nanochat/optim.py::_validate_step_inputs` 在任何组写入前拒绝 ηλ≥1。|该上界可能比实际峰值保守。历史不安全计划拒绝恢复，不静默重算，未改动历史文件。仍需按真实训练目标标定长期衰减。|
|OPT-02|`nanochat/gpu_profiles/runtime.py::configure` 禁用 qwen4 不适用的默认软截断融合，显式要求时提前报错。重复第一节的固定 logits CUDA 实验，训练和评测 CE 均为 10.00004578，对首个隐藏分量的梯度均为 +9.99954605。真实 BASE 单步重跑日志为 `fused_ce=false`，与初审中显式关闭融合的对照相比 54 个权重张量全部逐位相同，最大绝对差 0。|未实现无截断专用融合内核。未以单步结果推导吞吐收益。|
|OPT-03|`scripts/base_train.py` 在新建模型前拒绝单开专用 MTP 解码器却无预测目标的配置。SFT、`chat_rl` 在优化器建组后用 `nanochat/training_routes/mtp.py::freeze_auxiliary_decoder` 去掉专用层并裁剪同组矩，Stage 在 AdamW 建组后冻结专用层，保持原有参数布局。|当移除专用头会改变多 rank 的 Muon 分片宽度时，拒绝迁移旧矩。可以明确选择 `--load-optimizer=0` 新建 SFT 优化器。尚未验证跨卡重新分片或专用 MTP 的 RL 端到端跑法。|
|OPT-04|`MuonAdamW.load_state_dict` 在写入前核查已初始化的组、正整数步数、步数一致性、状态有限性及二阶矩非负。BASE、SFT、RL 精确续训按成功更新数要求状态齐全。初审的缺项、负步数、NaN 和负二阶矩注入均被拒绝，原状态未被替换。|允许未更新的空状态与显式历史热启动部分矩。未加入按参数名称验证所有历史配置或对每次更新全量扫描。|
|OPT-05|`nanochat/training_routes/stage_optimizer.py::make_optimizer` 为新建普通 AdamW 后训练保留 FP32 可训练嵌入表。小步长回归覆盖 BF16 来源、1e-5 学习率、FP32 矩和首步参数变化。|历史精确续训保留已存 dtype。没有为 BASE A 默认方案更换存储策略。FP32 嵌入增加显存，长期曲线未验证。|
|OPT-06|`nanochat/training_routes/parallel.py::StageGroup.sync_gradients` 在第一项梯度归约前汇总缺项。真实 Gloo 两进程中一个缺梯度，两个 rank 分别报告本地或对端错误，随后补齐梯度重试可成功。|未验证真实 NCCL。预检多一次标量归约，不保证进程突然退出后的全部故障恢复。|
|OPT-07|`scripts/chat_sft.py` 继承并保存 `muon_ns_steps` 和 `gdn_qkv_split`。BASE 8 步迭代组转 SFT、再恢复都成功。|未对每一种 GDN 分块与专家混合拓扑逐一运行迁移。|
|OPT-08、09|保留原有端点与 ε 策略。`scripts/chat_sft.py` 对普通及区域损失都在更新前检查本地总和，并汇总各 rank 的错误。|调度语义、标量 ε 敏感性与跨 rank 有限值相加溢出仍需单独评估。|

**训练和恢复实测**　在 WSL Linux 使用 PyTorch 2.9.1+cu128、Python 3.12.3，CPU FP32、SDPA、单线程、`TORCH_COMPILE_DISABLE=1`，隔离目录中的本地测试分片和 tokenizer。采用以下核心参数，以独立输出目录运行。

~~~bash
python -B -m scripts.base_train --device-type=cpu --compute-dtype=float32 --attention-backend=sdpa \
  --depth=2 --aspect-ratio=32 --head-dim=32 --max-seq-len=128 --device-batch-size=1 \
  --num-iterations=2 --total-batch-size=128 --dataset-path="$DATA" --eval-every=-1 \
  --core-metric-every=-1 --sample-every=-1 --no-prefetch --model-tag=mtpa \
  --mtp-attention --mtp --muon-ns-steps=8
python -B -m scripts.chat_sft --device-type=cpu --attention-backend=sdpa --model-tag=mtpa \
  --model-step=2 --sft-dataset-path="$CHAT" --max-seq-len=128 --device-batch-size=1 \
  --total-batch-size=128 --num-iterations=2 --eval-every=-1 --eval-tokens=256 \
  --chatcore-every=-1 --save-every=1
~~~

BASE 显示衰减 6935.04 → 0.004375，两步日志损失 11.428288、11.415878。SFT 成功热加载优化器，两步 CE 10.394701、10.383101。仅复制 SFT 第一步完整产物和 tokenizer 到另一空目录，将 `--model-step=2` 改为 `--resume-step=1` 继续，第二步 CE 仍为 10.383101。比较模型所有 24 个张量及完整优化器状态，均逐位一致。5 个辅助层张量相对 BASE 全部未变。此处关闭了周期验证，日志最低 BPB 为 inf，不作为模型质量证据。

**永久回归**　`OMP_NUM_THREADS=1 python -B -m pytest -p no:cacheprovider -q tests/test_optimization_audit_regressions.py` 在 RTX 4060 Ti、CUDA 12.8 运行，10 项通过、0 失败、0 跳过，20.39 秒。包括 GPU 和 CPU 损失及梯度、真实双进程 Gloo、恢复前故障注入和 MTP 参数更新。此前一轮并发工作区测试发现热启动只提供部分矩的兼容问题，修复后这一项与同时遇到导入时序问题的六项在 Python 3.10.20 独立复跑全部通过。

CPU 扩展验证采用 Python 3.12.3，隐藏 CUDA 设备。首次直接在并发编辑的目录运行，训练归档检测到 `eval/collect_dev.py` 在读取期间发生变化，按保护逻辑中止。重新隔离本地代码后运行下列 130 项，117 项通过、12 项跳过，1 项 RL 测试因隔离目录漏拷贝 `experiments` 包而导入失败。补齐包后单独复测该项通过，用时 16.56 秒。合计 118 项通过、12 项跳过。此次测试自行创建微型数据，不使用原始对话分片。

~~~bash
CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 python -B -m pytest -p no:cacheprovider -q \
  tests/test_{optimizer_gradient_policy,embedding_precision_optimizer,training_stability,precision_policy,training_config,muon_gdn,gpu_profiles,chat_rl_entry_smoke,base_signal_resume,sft_trajectory,optimization_audit_regressions}.py
~~~

本次修复针对正确性，未做同条件稳态速度或显存改善测量。以上专项为 **PASS WITH LIMITATIONS**，整个工作区的最终状态以总报告为准。

**最终兼容性补测。** 老版 B 部分状态导入的判断依据改为 require_initialized。精确恢复要求所有已更新参数的状态齐全，普通部分导入也拒绝坏的二阶矩。补测及新增第 11 项优化回归纳入总报告最后的大范围快照。另以实机教师数据核对 FP32、FP16、BF16 的损失、更新和确定性重放，见[总报告 6.3–6.4](LLM_FULL_AUDIT.md)。
