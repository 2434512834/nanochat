# Nanochat 本地文字模型全栈审计与修复验收

> **历史归档提示**　下文保留当时的启动命令和结果。当前单卡计划请在仓库根目录使用 `bash runs/ampere.sh a100 --plan` 或 `bash runs/ampere.sh a800 --plan`。旧实验子命令请按对应版本复现。

**本地项目具备从随机初始化训练文字模型的工程主干，仍未达到可签发全生命周期生产验收或 GPT、Claude 同等能力的程度。** 在 WSL 实际做出了随机初始化的模型，训练出了可重新加载的权重。使用同一个合成任务的小模型还连续做了 CPT、SFT、蒸馏、可验证奖励强化学习、偏好优化和生成。真实 RTX 小实验未通过开发集晋级，保留原门槛。A100、A800 两种正式配方固定单卡，尚未在对应设备完成全程。

本次先按原始要求审计，随后按补充指令增加三个 SH 并修复可重现的问题。基线有确认错误，状态为 **FAIL**。以下区分基线与修复后的证据。正式模型放行状态为 **BLOCKED**，原因是没有完成符合质量标准的候选和封存终测。工程测试结论在文末。

|要查的内容|文档和范围|
|---|---|
|从原料到推理各阶段如何运行|[训练生命周期](LLM_TRAINING_LIFECYCLE.md)，含 14 个阶段、七段 MID、独立支路、L1–L6 及所用数据|
|如何计损失、调度和更新|[优化专项](LLM_OPTIMIZATION_AUDIT.md)，含精度矩阵、梯度、AdamW、Muon、内存及 OPT 编号|
|具体参数的来源、优先级、建议值与触发条件|[配置专项](LLM_CONFIG_AUDIT.md)，含 BASE、SFT、原生 stage、推理和 C01–C10|
|各领域完成度和公开技术对照|[差距与评分矩阵](../规划/LLM_GAP_ANALYSIS.md)，含开源论文、GPT 和 Claude 一手资料。保留原始评分，5 分须有可靠的完整验证|
|如何启动、继续实施和验收|[实施路线图](../规划/LLM_IMPLEMENTATION_ROADMAP.md)，含训练命令、可选数据、P0–P3、冗余和兼容策略|

## 1. 任务边界与修改前记录

- 审计对象限定为本地 `D:\Python\nanochat` 工作目录。后续按指示接入了本机 Strata 的 Qwen4 教师。没有对 Git、提交、远端代码或多模态做审计。按指示跳过依赖 Git 的基线命令，测试时屏蔽运行记录器的 Git 查询。公开网页仅用于文献对标。没有把外部已训练模型的能力折算成本地从零训练的能力。
- 先读 [回归规范](../regression-audit-policy.md)。在改动原训练代码前，递归记录 658 个 Python、SH、TOML、YAML、lock 文件，按路径生成 SHA256 清单，清单摘要 `5f11288bef6e7b301e55bf2540e249b50501fa5f4093a51387e63d21bcd169f2`。另核对 JSON 配方和本地数据入口。覆盖 nanochat、scripts、tests、data、eval、tasks、runs、configs、experiments、dev、rsi、docs 及根入口。此摘要不覆盖所有语料及输出。重点人工追踪下述路径和反例，未逐行证明整个仓库的所有组合。
- 基线独立复制源码、配方和必要小样本，在 WSL 缓存隔离运行。第一轮收集缺 ijson、openpyxl 和独立 data_auditor 的导入路径，使用已有离线缓存补到隔离目录。之后将旧 4060 验收脚本解释器显式指向 Linux 环境。工作目录同时出现本次修复清单外的改动，包含依赖文件和运行记录等，均原样保留。测试按对应快照记账。
- 改前重点风险包括梯度与优化器误更新、预训练和微调目标不一致、前序模型误加载、词表错位、验证改变训练状态、训练题混入终测，以及 GPU 自动优化与配方互斥。先复现，再用相同输入测试正反例。验收计划为模型形状与损失、短训练 A/B、逐张量续训、真实阶段交接、候选隔离、三入口计划与本地数据、实卡更新和已覆盖目录回归。新增入口共享调度器，避免另建训练器。

## 2. 三个单卡入口

在 WSL 项目根执行。无参数是预检，`--plan` 只看最终计划，`--check` 还核对本地数据。实训必须显式使用 `--run`。完整示例与预处理、默认 Qwen4 蒸馏及可选 DPO 见[路线图](../规划/LLM_IMPLEMENTATION_ROADMAP.md)。

```bash
cd /mnt/d/Python/nanochat
bash runs/4060_full.sh --check
bash runs/A800.sh --check
bash runs/A100.sh --check
```

|入口|设备与作用|实际训练设置|
|---|---|---|
|[4060_full.sh](../../runs/4060_full.sh)|单卡 4060 含 Ti、4090、5090，自动识别|d2 宽 256，GQA 4/2，BASE 微批 1、2048 位置、20 步，MID 各 2 步，SFT 8 步。SFT 验证 8192 位置。本地首行只有 14 例，改用两行有 35 例，满足对应的 32 例要求。|
|[A800.sh](runs/A800.sh)|A800 正式，单卡|d32 宽 2048、16 头、SwiGLU 5504、DSA Top-128。BASE 131072 步，索引器 32 篇，七段 MID 各 100 步，SFT 500 步。|
|[A100.sh](runs/A100.sh)|A100 正式，单卡|采用同一正式配方和质量线，独立设备校验及输出目录。|

**单卡约束**　 SH 在导入 torch 前将 `CUDA_VISIBLE_DEVICES` 限制为首张可见卡，未设时用 0，显式隐藏时不重新暴露。实训验证一张卡、型号、计算能力、单进程且非 torchrun 环境。两个正式入口 BASE 与 SFT 全局均为 262144 个位置，设备微批都是 1，分别以 2048×128 和 4096×64 积累。模型更新用实际监督目标作分母。预检不验证显存、驱动或真实吞吐。

**调用链**　 [launch_text](../../scripts/launch_text.py) 的 `choose_device → build_plan → check_inputs` 复用 `formal_plan.compile_recipe` 与 `mid_train.compile_plan` 。[training_cycle.run_cycle](../../scripts/training_cycle.py) 锁定目录、写入计划、审计阶段和评测样本，训练分词器，调用 `train_direct`、索引器和 [stage_pipeline.run_pipeline](../../scripts/stage_pipeline.py)。V2 只把晋级模型交给下一个阶段。依次为 BASE、正式 DSA 索引器、知识/数学/代码/逻辑/指令/长文/融合、SFT、冷启动、Qwen4 序列蒸馏、联合 RLVR、Agent、可选 DPO、自纠错、训练候选。持续学习按配置贯穿。独立开发集选模和终测留在 [封存流程](../../eval/STRICT.md)，训练命令无权把失败候选签发为最终模型。

原 [4060.sh](../../runs/4060.sh) 保留原 LCCC 和算术实验用法。新增名称便于区分。新入口默认 BF16 计算、BASE FP32 嵌入、SDPA，关闭 BASE 融合 CE 与显式图等高耦合配置。索引器与自纠错有独立执行策略。RTX 训练长度可以调，正式配方没有为通过验证而缩减。已生成计划的目录只接受相同计划，修改步数、设备、SFT 验证预算需使用新目录。

## 3. 架构、参数与计算证据

|组件|实现、参数流与判断|
|---|---|
|Decoder-only 与初始化|[gpt.py](../../nanochat/gpt.py) 的 `GPT.__init__`、`init_weights`、`Block.forward`、`GPT.forward` 原定位 94–215、240–366、568–819。新训由 BASE 在 meta 构形后分配、初始化，续训加载检查点。词嵌入和 LM Head 独立，词表按 64 补齐，输出裁至逻辑 V。主路径前馈和注意力输出投影零初始化。原生词嵌入实际标准差 0.8，头 0.001，qwen4 为 0.02。不存在统一 initializer_range。|
|维度|[model_config.py](../../nanochat/model_config.py) 22–84、101–172 配置类默认 T=2048、L=12、D=768、H=6、KV=6。训练默认另走 [training_cli](../../scripts/training_cli.py) 45–46、129–147 与 [model_scale](../../scripts/model_scale.py) 的 `preview_model` 和 `build_model_meta`。D20、比例 64、头宽 128 产生 D=1280、H=10、KV=2。V 由 tokenizer 给出。D≥24、D 可整除 H、每头宽为偶数、H 可整除 KV，DSA/MLA 有额外约束。前馈通常为 4D 或按指定倍率向上对齐。|
|归一化与残差|[gpt.py](../../nanochat/gpt.py) 54–145 与 [attention_common](../../nanochat/attention_common.py) 33–112 有嵌入归一化、Pre-RMSNorm、QK norm、残差、最终 norm、偏移混合和可选残差分支。普通 RMS 使用 `F.rms_norm` 默认 eps，不带可学习缩放。主线无须新增 Post-Norm、标准 LayerNorm、全部线性 bias 或强制绑权重。|
|位置|[gpt.py](../../nanochat/gpt.py) 372–421，原生 RoPE 基频 100000，qwen4 10000000，按 qsa_rope_dim 或头宽一部分旋转。另见 [rotary](../../nanochat/training_routes/rotary.py) 的 linear/NTK。无相加的可学习绝对位置表。长旋转表预分配与有效上下文上限需区分。扩窗要按检查点、训练长度、实测长度与请求预算共同约束。|
|激活与 logits|[gpt.py](../../nanochat/gpt.py) 68–92、514–521、785–819 有 ReLU²、SwiGLU 等。标准主线无 GeLU 切换必要。原生 logits 软截断，qwen4 保留原始 logits。CE 按训练目标掩码计量，预训练与 stage 的忽略值分别按各自协议使用。独立 MTP 头要求实际辅助目标。|
|注意力掩码与标签|[dataloader](../../nanochat/dataloader.py) 的 `tokenizing_distributed_data_loader_with_state_bos_bestfit` 及 [chat_sft](../../scripts/chat_sft.py) 的会话打包把输入与下一词目标错开。独立文档可隔离并重置位置，SFT 只监督指定回复。因果/滑窗/文档边界决定可以读什么，损失掩码决定哪些位置参与梯度。没有通用公开 padding_mask 参数，外部填充样本需要转换为内部约定。|

## 4. Attention 五层核查

表内的“接入”指存在可到达的实际路径。正确性列给出局部见证和限制。末列的性能入口需要分别实测，不由功能测试推断加速。具体研究分支只在其配置下生效。

|层|实现、开关与训练/推理路径|正确性与回退|性能证据与边界|
|---|---|---|---|
|L1 信息表示|[attention_class](../../nanochat/attention/__init__.py) 19–48 分发 MHA、GQA、MLA、GDN+QSA、DSA、KDA 与 GDP 混合。原生稠密层支持 KV=1 的形态，BASE 的 `gqa-2/4` 是 KV 头数，不接受独立的 gqa-1。另有 `gdp+sparse-mqa`。|[mla](../../nanochat/mla.py) 8–49、[dsa](../../nanochat/attention/dsa.py) 14–141、[gdn](../../nanochat/attention/gdn.py) 69–138、[qsa](../../nanochat/attention/qsa.py) 和 [hybrids](../../nanochat/attention/hybrids.py)。见 test_vendor_attention、test_dsa、test_qwen4_residual_parity。不同结构权重不可自动互换。|RTX 实验执行 GQA，A 系列 DSA 只验证计划，不能用前者证明后者收益。|
|L2 计算范式|[attention_common](../../nanochat/attention_common.py)、[delta_chunk](../../nanochat/attention/delta_chunk.py)、[selection](../../nanochat/attention/selection.py)、[csa2](../../nanochat/attention/csa2.py) 分别涉及因果稠密、递归状态、稀疏选择与压缩。线性递归和注意力可按层混合。|test_attention_upgrades、test_attention_dropout、不同位置的选取和打包测试覆盖部分组合。保留各自的 PyTorch 数学实现。稀疏预算不等于等比例节约总 FLOPs。|需同时测召回、注意力质量、选取耗时、预填充和解码。未证明长序列占优。|
|L3 GPU 后端|[flash_attention](../../nanochat/flash_attention.py) 19–20、113–268、285–366、432–518。可选 auto、sdpa、fa2、fa2-torch、fa3。混合层另有 [FLA](../../nanochat/attention/fla_train.py) 和 [Triton](../../nanochat/attention/sparse_cuda.py) 路径。|自动选择考虑设备、依赖、dtype、形状和文档边界。显式要求不兼容则拒绝。test_attention_fallback、test_attention_kernels。缺 FLA 或不符合 FA3 条件的项标记跳过。没有独立 FlashInfer 或 cuDNN 强制入口，SDPA 内部分发不计为已验证。|单卡 RTX 训练实际使用 SDPA。没有跨后端等预算速度、梯度与内存排名。|
|L4 缓存|[engine.KVCache](../../nanochat/engine.py) 26–158，GPT.forward 原定位 623–649、775–782。稠密 KV、MLA latent、递归层状态、部分 DSA 索引复用。前缀缓存 279–348。|test_kv_cache_gpt、test_attention_upgrades、test_engine、test_continuous_batch 比较增量、批量和缓存边界。短查询按窗口裁 K/V，多查询有掩码。独立 [index_reuse.select_indices](../../nanochat/attention/index_reuse.py) 主要为研究测试调用，不作所有索引路径已接入的证据。|KV Cache 服务生成。普通教师强制预训练不需要逐词保存 KV。多请求隔离和复用收益需要负载测试。|
|L5 调度|[Engine.generate_steps](../../nanochat/engine.py) 361 起支持分块 prefill。[ContinuousBatch](../../nanochat/continuous_batch.py) 81–148 按长度合并，存在前缀拷贝。[chat_serve](../../scripts/chat_serve.py) 提供本地贪心 NDJSON 流。|test_continuous_batch 包含本地 HTTP、取消和增量一致性。无完整分页 KV 分配器及通用 Paged Attention。融合和 CUDA Graph 有条件接入 BASE 及特定运行时，不能等同于通用 decode 图。|[infer_bench](../../eval/infer_bench.py)、[online_bench](../../eval/online_bench.py) 可继续测 TTFT、逐 token 延迟与并发吞吐。未完成长期并发验收。|

**生成协议。** [generation_config](../../nanochat/generation_config.py) 统一温度、Top-K、种子、停止预算及工具开关。没有普遍的 Top-P 和重复惩罚配置。原生贪心、随机采样、停止与对话解析可以执行。零 logits、温度 1、K=1、种子 42 的 512 行样本中四个 token 计数为 132/137/114/129。实现按阈值保留边界并列，见 `tests/test_engine.py:test_top_k_keeps_all_cutoff_ties`。保留历史语义，若产品要严格 K 个候选，须版本化新增策略与确定性并列规则。

**边界。** 修复前逻辑 V=267、物理表 320，ID 267 可以走直接生成和 Engine。现在两个公开生成入口与批量调度都在改变 KV 前拒绝空输入、负值、布尔或越界 ID。内部张量级 `GPT.forward` 仍依赖上游验证，以免每步强制 GPU 同步。测试中 T=8 的模型对 9 个位置可因旋转表预留而直接输出 [1,9,267]，对外必须走 context policy。裸 forward 的成功不扩大服务上限。HTTP 同名字段不再后值覆盖前值。

## 5. 已修复问题与有限承诺

以下编号对应分报告中**修复前**的证据和行号。函数名用于在改动后的文件重新定位。P0 仅在各自触发条件下阻断，不能据此断言每种预训练都会失败。

|编号与优先级|触发、影响和已实施修复|验收依据|
|---|---|---|
|OPT-01 / C01 · P0|短训练按时长外推 Muon 衰减，使 ηλ 远大于 1。加入 [safe_muon_decay](../../nanochat/training_routes/decay.py)，由 [base_train](../../scripts/base_train.py) 检查学习率峰值与矩阵长宽倍率。危险新训在安全时仅保留批量缩放并告警，危险旧断点拒绝续训。|下表同一 20 步对照与 test_optimization_audit_regressions。常规未越界计划保持原值。|
|OPT-02 / C06 · P0|qwen4 原始 logits 被融合 softcap CE 改写。[runtime](../../nanochat/gpu_profiles/runtime.py) 与 [loss](../../nanochat/gpu_profiles/loss.py) 在不相容时关闭默认融合，显式强开报错。|受控 CUDA 训练 CE 由 4.322599 恢复到和评估相同的 10.000046，梯度从 −1.720962 回到 +9.999546。真实 4060 Ti 小型训练保存成功。|
|M1 · P0|[GDN](../../nanochat/attention/gdn.py) 参考路径将逐头归一化的四维值直接乘展平门控。统一最后两维后相乘，保留 BF16 转换顺序。|独立逐头参考、非方形头、前后向、分块和逐 token 回归。[训练统计测试](../../tests/test_training_stats.py) 另以真实 GPTConfig 修正旧夹具缺属性。|
|OPT-03 / C05、OPT-07 · P0/P1|专用 MTP 头无目标、转 SFT 后梯度缺失或非默认组装载不一致。BASE 拒绝无深度的专用层，[mtp](../../nanochat/training_routes/mtp.py)、[optim](../../nanochat/optim.py) 和微调入口按主目标处理辅助参数并保留状态。|真实双步 MTP BASE → 双步 SFT，恢复后 24 个模型张量和优化器逐位一致，专用层 5 张量不变。|
|OPT-04/05/06 · P1|[optim](../../nanochat/optim.py) 在载入时核有效值和步数，[stage_optimizer](../../nanochat/training_routes/stage_optimizer.py) 对新建 AdamW 的可训练嵌入保留 FP32，[parallel](../../nanochat/training_routes/parallel.py) 在归约前共同检查缺梯度。|无效状态注入、微小更新及真实双 rank Gloo，详见[永久测试](../../tests/test_optimization_audit_regressions.py)。老状态沿原精度路径，未推断 NCCL 等价。|
|L1–L3 / C02、C10 · P0|[train_direct](../../scripts/training_cycle.py) 分开首次加载与恢复，末步评测未落盘时补验。[evaluate_stage](../../eval/stage_metrics.py) 恢复训练模式。[长窗示例](../../runs/training_cycle.example.json) 明确交接批量。|连续三次中断恢复、带 dropout 的 CPT 轨迹一致。131072 示例只校验 T 与批量。见[回归](../../tests/test_text_lifecycle.py)。|
|L4–L6 · P0/P1|[strict](../../eval/strict.py)、strict_run、collect_dev、run_matrix 加入开发/终测排除清单与样本指纹核对。[admission](../../nanochat/training_routes/admission.py) 统一训练行重复键和非有限数拒绝。[checkpoint_manager](../../nanochat/checkpoint_manager.py) 补独立 RLVR 目录映射。|冲突数据拒绝，分离数据正常，重复 chosen 不产出权重，RLVR 模型可独立生成。**旧冻结目录缺少新的 exclusions_digest 时需用原清单、报告在独立目录重核**。精确比对未证明不存在语义近重复。|
|C03–C04 · P0|自动 GPU 选项曾在 DDP、FP8、持续训练、微步数不足或 32 位 CE 边界上硬失败。runtime 结合 [execution](../../nanochat/gpu_profiles/execution.py) 决定实际开关，显式要求保留硬错误。|[test_text_runtime_guards](../../tests/test_text_runtime_guards.py) 模拟 A100/A800/H100 调度，32×2048×32768 关闭默认融合，31 行可选，显式冲突拒绝。非目标卡实测。|
|C07–C09 · P1/P2|[SFT 参数解析](../../scripts/training_cli.py) 禁止缩写静默失效。D12 参考在目标跨度超长时去除跨层残差，在稠密前缀超长时保留至少一层专家，原可用组合不变。[context_eval](../../eval/context_eval.py) 根据任务种类与最少例数决定默认 repeats。|回归覆盖 matrix-l 与完整名称、D20 目标和 D12 参考、默认 join 每位置 8 题及显式小规模探针。|
|I1 · P1|生成 ID 与 HTTP 契约修复见上节。|test_text_runtime_guards、[真实 HTTP 用例](../../tests/test_continuous_batch.py)。|

## 6. 数值与全链路验证

### 6.1 短训衰减 A/B 和复测

WSL CPU，FP32，关闭编译，原 `scripts.base_train` 实际入口。D2 宽 256，GQA 4/2，T=512，设备 1、全局 512 位置，20 步，预热 2，独立文档且重置位置。固定 V=32768 测试词表与每个 split 220 条合成文档，首步 432 个目标。检查序列化 `transformer.h.0.mlp.c_fc.weight` 的 FP32 范数。

|条件|0|5|10|15|20|验证 BPB，第 0/10/20 步|
|---|---:|---:|---:|---:|---:|---|
|旧公式，输入 WD=0.28，有效系数 3999.744|12.797663|1083.237427|10887.338867|5657.295898|4968.700684|10.612415 / 9.738106 / 8.567838|
|旧版对照 WD=0|12.797663|12.818056|12.846025|12.863645|12.869771|10.612415 / 9.665409 / 9.125290|
|修复后，输入 WD=0.28，有效系数 0.00875|12.797663|12.817792|12.845604|12.863179|12.869291|10.612415 / 9.665407 / 9.125287|

旧公式首步的高矩阵有效 LR 为 0.000625，乘衰减为 2.49984，足以令被掩码选中的分量翻转。修复后第 20 步相对初始变化范数 0.239392，所有检查点张量有限。错误配置在这个极小验证集上的末步 BPB 甚至更低，所以必须独立核对更新量与优化器状态。这个对照不能用来选择长期最优衰减。

### 6.2 随机初始化至输出

- **RTX 4060 Ti 实卡。** 实际命令为 `TORCH_COMPILE_DISABLE=1 NANOCHAT_OFFLINE=1 bash runs/4060_full.sh --run --run-dir <隔离目录>`，当时为加入教师前的同一 BASE 配方。用真实本地数据、200 万字符训练 BPE 到 32768。20 次成功更新，40960 个输入位置，40844 个监督目标。每目标损失由首步 10.397613 到末步 9.922497。5 篇文档 17995 字节的 BPB 从 3.409313 经 3.331637 到 3.248118。19/19 权重张量改变且全有限，首层 c_fc 变化范数 0.382645，输出头 24.438354。此 run 未记录逐步梯度范数，不能据此排除长程数值风险。
- 修复后一次并发运行在 `tokenizer.get_token_bytes` 首次 CUDA 张量分配时返回设备繁忙或不可用，其他任务仍在运行。待负载下降后用原计划复跑，成功到 20 步，checkpoint ID 为 `7e3be9acc42b47768e4ca2c9bc431c82`。和最初成功运行在第 20 步比较，全部 19 张量逐位一致。再执行相同目录重用权重，评测明确打印两套分数。开发集 1/15 与 3/84，所需最低为 9/15 与 42/84。退出码 1，`decision-1.json` 为 false，未晋级。不能声称此次 RTX 正式顺序跑完了 MID、后训练或终测。
- **独立完整交接测试。** [test_text_curriculum_smoke](../../tests/test_text_curriculum_smoke.py) 在全新临时目录用 CPU 和实际子进程训练小型 BPE、从零训练 BASE 2 步，CPT 1 步，SFT 16 步，序列蒸馏 1 步，RLVR 1 步，DPO 1 步，重载并贪心生成。检查每段权重变化、有限性与原生阶段父 ID。BASE BPB 8.051856 → 8.023482，SFT BPB 8.0508 → 0.0400。为使小模型产生可核验且有变化的在线奖励，合成问答只教常量 2，32 个真实采样中 30 个通过，DPO 后验证损失 0.692881。此为诊断合同，不读取或修改正式晋级策略。它未覆盖七段完整 MID、联合多域和 Agent 循环。另有 test_raw_to_weights 覆盖原始 JSONL → Parquet → tokenizer → BASE → CPT → 重载。
- **中断与恢复。** 早期 CPU 独立 SFT 实验从步骤 1、再从步骤 2 恢复至 3。19 个模型张量、优化器、tokenizer 与非时间状态逐位一致。固定提示“测试”经参考生成、Engine、prefill 分块 1/3、两请求批量返回相同 ID 序列 `[32,49,56,57,8517,120]`。修复后的 V2 调度专项在 1、2、3 步后分别中断，末步补评，13 个张量及其优化器、游标、RNG 和更新记录与连续训练一致。带 dropout=0.5 的 CPT 在修复前模式为 T/F/F 与 T/T/F，12 张量不同，修复后为 T/T/T，末损失 5.5883126，最大差 0。
- **性能边界。** 同一 RTX 短实验的两次日志分别有 5468 和 2981 input tok/s，仅统计 9 个稳态步，峰值 allocated 2555.71 MiB，reserved 2708 MiB。存在并发负载和冷启动差异。无独占、重复、同环境配对基准，不能判断性能提升或排除退化。Flash、FP8、长窗、真实 A100/A800 性能均未在本次验收。

### 6.3 实机 Qwen4-35B-A3B 教师

- **资产与取舍。** 工作区的原厂检查点目录只有 5/33 个权重分片且缺少完整分词器。此次使用本机 `D:\Python\Strata\Data\models\qwen4-35b-a3b` 的 Strata Compact v3 + PLE Q4 量化版。只读取文字回答，无视觉训练。参考已有[资产清单](../../outputs/qwen4_official_parity/quantized_asset_audit.json)，本轮实测身份以实际启动参数、服务模型列表与响应中相同的 `qwen4-35b-a3b-compact` 为据，未重新计算全部大文件摘要。不宣称官方原精度同权重等价。
- **采集和隔离。** 使用本机回环接口、温度 0、每条最多 192 个新 token。由 [qwen4_teacher.produce](../../scripts/qwen4_teacher.py) 从[独立编写的题目](../../data/teachers/qwen4_prompts.jsonl)读取 32 条，只将问题传给服务，不传参考答案。用全文或末行与参考答案比较，要求完整停止，保留 20 训、6 验，拒绝 6 条。末行核验不能证明解释中的每句话正确。数据包仅用于接入验证，无法代表领域教学质量。原生学生独立编码，真实小模型训练、验证最大长度分别 426 和 976。输出[清单](../../data/teachers/qwen4_35b_a3b/manifest.json)记录分区计数、SHA256、拒绝 ID、模型与设置。采集后停止本次启动的教师服务，普通训练仅需离线数据。
- **接入。** 三个 SH 默认启用这套序列蒸馏。训练前以及 `training_cycle.check_teacher_inputs` 在执行蒸馏前检查输入、计数、分区、配方与文件绑定。普通训练不加载教师参数。不存在跨词表 logits 对齐或双模型同卡驻留。若用 `--distill` 另选数据，按通用序列蒸馏契约处理。正式使用建议提供单独审核的 `--qwen4-teacher DIR`，避免把少量接线样本理解为已经完成能力迁移。
- **实训。** 另建完全隔离的诊断任务，复用本地新训 tokenizer，不复用未晋级的 BASE 权重。RTX 4060 Ti，d2 宽 256、GQA 4/2、T=1024、微批 1、全局 1024。随机初始化后训练 BASE 3 步、LCCC SFT 3 步，再用真实教师包执行 `scripts.distill_train` 20 步，启用 reject 分区保护、显式 SDPA、BF16、无图。验证损失 10.3065102 → 10.2973008。与 SFT 末次检查点比较 19/19 个模型张量改变且全有限。这个独立训练实验不对正式 V2 进行晋级，不能跨实验直接推广模型。
- **续训与差异。** 跨输出目录直接复制第 10 步后恢复，原合同按预期拒绝。重新创建独立的连续与中断实验，在各自固定目录执行。中断实验在第 10 步保存后退出 75，以 `--resume-step=10` 恢复至 20。默认 CUDA 两次实验第 10 步在 1 个 Q 投影张量出现最大差 1.86×10⁻⁸，第 20 步 4.84×10⁻⁸，AdamW 一阶矩末差 6.73×10⁻¹¹。差异在中断前就存在，未归因于恢复动作。另测 `CUBLAS_WORKSPACE_CONFIG=:4096:8`，调用 `torch.use_deterministic_algorithms(True)` 并将 `torch.backends.cuda` 的 `enable_flash_sdp`、`enable_mem_efficient_sdp`、`enable_cudnn_sdp` 都传 False。数学 SDPA 下第 10、20 步权重与完整优化器状态均逐位相同，验证损失 10.2973018。用 CPU FP32 重载并生成 4 个 token 成功。后者为专门的确定性对照，默认训练保留原有后端调度。

### 6.4 最终入口复跑和精度对照

加入 Qwen4 后，三个入口均再次通过 `bash -n` 与本地 `--check`。另启新目录运行实际 RTX 默认计划。训练 tokenizer 后，[check_student_inputs](../../scripts/qwen4_teacher.py) 通过真实 `encode_row` 按 4096 上下文核验两份教师样本，再开 BASE，避免长训练后才发现超长标签。第 20 步 checkpoint ID 为 `82e54fcd25624ef39df29f0c29705767`。BPB、两个分数和未晋级结果同 6.2 节，9 步稳态报告为 4234 input tok/s，峰值 allocated 2555.71 MiB。V2 没有提前使用冷启动后的教师数据更新 BASE。

[本地验证记录](../../outputs/text_stack_audit/validation.json) 保存了校验摘要、验证得分、模型标识、配方中的教师参数、实际 stage 输入哈希和数值探针。另用同一 SFT 权重、教师包首行 150 个监督目标、原生 `objectives.make_objective("distill")` 和 AdamW 做独立 CUDA 单步对照。裁剪上限 1，FP16 探针启用 GradScaler 初始比例 128。FP16 只是算子探针，三个入口都使用 BF16。

|计算|CE|裁剪前梯度总范数|完整更新范数|改变的张量与状态数|
|---|---:|---:|---:|---|
|FP32 严格参考|10.316581|1.733684|0.03065185|19/19，19 份状态|
|BF16|10.316818|1.730101|0.03064718|19/19，19 份状态|
|FP16 加缩放|10.316590|1.733951|0.03065015|19/19，19 份状态|

三个分支均有有限梯度和非零更新，同一条样本的接近结果不足以宣布全精度等价。BF16 可用于大量矩阵运算，FP32 应优先用于敏感归约、统计量、优化器矩和需要保留小步更新的权重。减少显存占用时先对照分块和重计算。SFT、RL 末端调度值与低精度边界仍按 OPT-08、09 跟踪。未建立将所有训练状态转为 BF16 的依据。

## 7. 测试、历史回归和剩余问题

**环境。** Linux WSL2，内核 6.18.58.1-microsoft-standard-WSL2，主环境 Python 3.12.3，PyTorch 2.9.1+cu128，CUDA 12.8，驱动 621.47，RTX 4060 Ti 16 GB，SM 8.9。flash-attn 2.8.3，rustbpe 0.1.0，tiktoken 0.11.0，pyarrow 21.0.0，pytest 8.4.2。补充核验包含项目 .venv。Linux 隔离环境从已有离线缓存安装 ijson、openpyxl、jsonschema 和 xlrd，将独立 data_auditor 的上级目录加入 PYTHONPATH。未对用户原依赖环境做全局升级。

**主命令。** 在复制的本地源码和所需小样本中运行。代码检查没有使用远程仓库。按范围排除 Git 快照、涉及 Git 操作的环境及仓库任务和视觉聊天测试。硬件与附加包跳过另列，没有统计为成功。

```bash
export NANOCHAT_4060_PYTHON="$(command -v python)"
export NANOCHAT_RUN_SFT_TRAJECTORY=1
export PYTHONPATH="$PWD/data:$PWD:${PYTHONPATH:-}"
python -m pytest -q -ra -p no:cacheprovider tests data/tests data/data_auditor/tests \
  --ignore=tests/test_git_snapshot.py --ignore=tests/test_vision_chat.py \
  --ignore=tests/test_repository_task.py --ignore=tests/test_agent_environments.py

NANOCHAT_RUN_PRECISION_MATRIX=1 NANOCHAT_RUN_CAMPAIGN_SMOKE=1 python -m pytest -q -ra -p no:cacheprovider tests/test_precision_matrix.py tests/test_campaign_process.py

CUDA_VISIBLE_DEVICES="" NANOCHAT_TEST_TEXT_CHAIN=1 python -m pytest -p no:cacheprovider -q tests/test_qwen4_teacher.py tests/test_launch_text.py tests/test_training_cycle.py tests/test_cycle_gates.py tests/test_stage_training.py tests/test_strict_evaluation.py tests/test_text_lifecycle.py tests/test_text_curriculum_smoke.py
```

|轮次|结果及解释|
|---|---|
|基线|1880 通过、5 失败、41 跳过，429.72 秒。4 个 GDN 和参考形状问题，1 个统计测试夹具过期。此前隔离收集和环境异常已重跑。|
|修复中间快照|1913 通过、5 失败、41 跳过。3 项新测试写只读 attention_backend、1 项旧分片夹具缺 device、1 项旧 B 配置部分状态导入不兼容。修复测试构造，并改为精确恢复严格要求完整状态、部分导入校验已有状态。后续相关批次 72 通过、0 失败。|
|最终大范围快照|1941 通过、0 失败、42 跳过，共 1983 项，522.13 秒。快照含三入口、Qwen4 数据包和修复。42 项包含外部 Qwen live 26、缺 FLA 8、FA3 条件 3、缺 xlwt 1，另有下两行单独执行的 4 项。快照 1011 个文件的清单摘要为 `753276fc28cc23e5684e1f0e42f2afb8e64da11c0895bfe0a393141362211375`。|
|附加精度和 campaign|3 通过、0 失败，74.33 秒。单独开启进程级 FP32、CUDA FP32/BF16 和 campaign 小流程。与上一行有重叠，不累加。|
|新增学生编码预检后|最终工作目录定向 73 通过、0 失败，163.48 秒。覆盖新增教师包、全部三个入口、V2、严格选模、各 stage、生命周期回归及真实 CPU 交接。与大范围快照相比，新增预检涉及 scripts/launch_text.py、scripts/qwen4_teacher.py、scripts/training_cycle.py、tests/test_qwen4_teacher.py。大范围结果与末次定向结果分列。|

### 九类历史风险

|规范条目|已执行证据与实际限制|
|---|---|
|4.1 CUDA 与生命周期|test_gpu_profiles 的捕获 stream 生命周期与图重放，CUDA 单卡训练、缓存及恢复。未覆盖任意扩展内核、长时间争用。|
|4.2 数值稳定|见 6.1、6.4 和优化专项。含 NaN、Inf、极值、非连续张量、缩放、溢出及更新拒绝。未穷举所有 dtype、mask、形状和硬件组合。|
|4.3 训练正确性|test_training_stability、test_loss_eval、test_chat_rl_entry_smoke 及实际交接，检查零监督、跳步与权重更新。联合多域长期奖励未验。|
|4.4 采样与边界|test_engine、test_context_policy、test_text_runtime_guards、真实生成。Top-K 保留并列，显式记录与严格 K 的区别。|
|4.5 KV 与注意力|test_kv_cache_gpt、test_attention_upgrades、test_continuous_batch 及 GDN。FA3、FLA、长时间吞吐和最大边界组合未验。|
|4.6 Checkpoint|BASE、SFT 多次中断、CPT dropout、MTP 热启动、真实教师续训、坏状态拒绝、旧 B 兼容。跨拓扑精确恢复未验。|
|4.7 数据与分词器|原始转换、Rust BPE、中文往返、样本指纹、教师包变更和输出边界。未核实全部原始语料近重复和语义泄漏。|
|4.8 分布式与优化器|双 rank Gloo 故障注入、专家分片和状态有效性。三个主入口固定单卡，未测真实 NCCL 多机。|
|4.9 性能与质量|有实测耗时、吞吐和显存记录。未做排除并发干扰的完整性能 A/B，性能回归结论保留。|

## 8. 最终判断

**修复工程验收为 PASS WITH LIMITATIONS。正式模型发布为 BLOCKED。** 随机初始化、BASE、CPT、SFT、偏好对、DPO、RLVR、实际教师蒸馏、检查点重载、推理、评测与拒绝晋级均有执行证据。部署具有本地流式服务。联合强化学习、持续学习、索引训练、量化和长上下文具备不同范围的实现，尚无同一正式候选从第一步到封存终测的全链证据。

1. **必须继续做。** 在目标单卡验证首次更新、容量、重启、完整七段 MID 和全部正式后训练。为模型能力采集足量独立证据，覆盖指令遵循、中文/英文、多轮、推理、引用、幻觉、拒答与误拒、奖励投机和回退。保持开发、选择、终测隔离，未通过门槛不得宣称完成。正式训练还需复核教学数据与目标任务的一致性。
2. **建议按证据继续。** 补充跨硬件和长程故障测试、同预算配方消融、模型导出重载、长上下文分段正确率及并发服务压测。真实 GPT、Claude 能力比较应固定版本、相同题目、工具权限、上下文与作答预算，预先规定计分和盲评方法。没有这样的同场结果，无法推断达到同等能力。
3. **无需为清单齐全而引入。** 多套互斥 Norm、位置编码、偏好损失、优化器和推理平台，以及未经测量的 FP8、FP4 和新稀疏变体。可以先围绕当前已验证的单一路径继续开发。详见[优先级与验收标准](../规划/LLM_IMPLEMENTATION_ROADMAP.md)。
