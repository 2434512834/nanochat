# 评测、训练与事实绑定复核

**D32 正式训练仍为 BLOCKED。** 已修复固定标签泄漏、MID 满组遗漏和本次 A800 小模型 MHA 续训分歧。保留逐位一致的验收标准。未解决的主要问题是短事实反事实绑定、跨长度复制、全仓失败和正式规模恢复。

最终只对 nanochat/optim.py 的 _prepare_fp32 选择 `dynamic=True`。关闭分段追踪后，普通执行模式的 MHA、DSA 连续 4 步与 2+2 步均通过。最终版本的 CPU 定向复测 115 通过、41 跳过，A800 定向 94 通过。三套实现的对照与失败分别见下文。六组主回归在优化器修改之前完成，未把后续定向通过当作全仓转绿。

跨版本另算。旧版与最终版从头运行的每步观测损失完全相等，第四步 MHA 均为 5.5542385101、DSA 均为 5.5542282104，但第四步权重最大绝对差分别为 2.57045e−7 与 2.17206e−7。不能跨版本声称逐位一致。原始数据见 GPU 包 cross_dynamic.json。

## 修改前记录

本地 main 为 3d4f8b605137a8d5b94e017465a5d41ee3aaaa11。保留未提交的上轮 5 个 Python 文件、4 份文档、独立 D32 验收修改和全部未跟踪产物。在已运行的 Ubuntu 云端 HOME 新目录分别保存基线、候选与记录。现有环境 Python 3.11.10、PyTorch 2.9.1+cu128、单 A800，其他作业在使用显存。不得启动正式训练。遵守 docs/regression-audit-policy.md。

|路径与基线|风险、修复假设和计划|
|---|---|
|data/capability_tasks.generate_split → write_dataset → verifiable_tasks.load_split → chat_sft / fixed_eval。1000 组 dev 原规则 6000/6000，历史置换后 2691/6000|新版本解耦标签、实体与位置。检查语义重建、固定规则、成对事实、训练隔离、种子与完整回合。旧结果不覆盖，不以新题分数冒充旧题提升|
|scripts/prepare_formal_data.mid_rows → prepare。63 至 65、127 至 129、192 篇产出 0、0、1、1、1、2、2 组|排他上界丢满组。核对空集、重复、余数、分区与逐篇顺序，不向已有产物写入|
|scripts/base_train → Muon → checkpoint。旧报告第 3 步二阶矩分歧，新主干严格模式已限定优化器 eager|复核现有 4 对 2+2 测试及已保存的 CUDA 观测，禁改容差。核查全仓依赖、CUDA 流、数值、梯度、采样、缓存、恢复、数据、分布式和性能|
|nanochat/local_recipe.build → _plan → replay → SFT。旧校准 896 降至 807 样本|保留现有多来源入口与预算，新增可选样本与文档覆盖下界及有效份额容差。风险为不可行配额、伪文档或重放漂移。比较实际确定性序列、上限、冲突与提交口径|
|training_routes.pipeline_audit → SplitGuard → 奖励头。原先仅精确摘要|检查显式语义簇交叉和角色边界。未提供内容的导入摘要不能宣称完成语义比对。验证父权重、预算和零信号拒绝|
|独立短文本实验、scripts/dsa_copy_probe 与真实选择器|固定题、种子和配对变量，记录反事实、无关扰动、插值和外推。未过短题不扩长训练。D32 只读容量预检，不启动正式训练或扩大 RLVR|

## 实测范围与证据

**BLOCKED**。这份复核只使用对话中列出的要求。没有启动 D32 正式训练，没有推送、替换语料、清理共享内存或覆盖旧检查点。新运行均放在云端 `/root/nanochat-facts.Ev9Egm`。原始 CPU 包 [cpu-review](../../outputs/facts-review-Ev9Egm-cpu.tgz) 的 SHA256 为 `facbefd4188356332f463bc72af21955c60681d6ff95bbcf7110cd771ffe79cd`。包内 `cpu.sha256` 逐项绑定数据、测试日志和脚本，`code.sha256` 记录目标源文件摘要，`corpus.sha256` 记录 LCCC 训练分片与分词器摘要。

WSL 没有已安装发行版，按授权改用云端 Linux。Ubuntu 22.04，Python 3.11.10，PyTorch 2.9.1+cu128，A800 80GB PCIe，驱动 535.104.05。基线准备后，工作树 HEAD 由 3d4f8b6 移至 ce3656fa8eedbbd4c56006c91279eadbd35d64ea。云端按新版本补齐变更，核对 7 个核心文件与 5 个实验、测试文件的摘要。其他并发工作后来修改了 DSA 重计算、indexer、测试和 D32 文档，不包含在这组结果里。源文件的 CRLF 按仓库现状保存，空白检查使用 `git -c core.whitespace=cr-at-eol diff --check`。

## 逐项台账

|编号|基线、根因和处理|复核及边界|
|---|---|---|
|01 P0|旧评测的 U/V/Z 分别暴露事实角色。data/capability_tasks.py 的 generate_split、memory_group、grounding_group 用独立随机流置换原代号、主体、干扰和问题顺序，保留时间先后和无关任务的样本流。描述性元数据不进入输入|before.json 与 after.json。dev 1000 组，旧规则 6000/6000 → 1996/6000，重标后 2691 → 2031。新题逐条从事实重建答案，旧规则不再可靠。仅证明这条捷径失效。数据版本 v2，旧 v1 清单不再获准进入新版验证入口，历史结果仅可用原版本复核|
|02 P0|scripts/prepare_formal_data.py 的 mid_rows 排他终点漏掉整倍数末组。修正为包含完整右界|63、64、65、127、128、129、192 篇从 0/0/1/1/1/2/2 组变为 0/1/1/1/2/2/3。另测空集、去重、跨分区、余数和顺序。未重写已生成的 MID|
|03 P1|历史 MHA 逐位恢复失败。experiments/facts_evidence.py 递归比较原始四组 full/part 文件及 RNG，另加 tests/test_gpu_four_replay.py 重跑|见后文。保留所有失败与首个差异，不以损失接近替代一致性|
|04 P0|补齐缺失的 research、rsi、配置和导入路径。runs/acceptance.sh 需明确共享解释器。早期 SSH 中断后用独立目录重跑各组|以 repeat0 至 repeat5 结束日志计数，排除早期不完整运行。辅助测试按项目的包导入方式分别运行。全仓未通过|
|05 P1|复用 nanochat/local_recipe.py 的多来源 SFT、配额、重复上限与回放。build 增加可选覆盖门槛，对实际抽取序列计数并写入配方哈希，replay 重建核对|见 shares.json。仅验证计划及其重放，已提交样本仍按 committed_distribution 统计。没有把 1/7 写成生产配方|
|06 P1|短事实使用独立留出、事实交换和无关扰动。首次探针中只有缺失题有特定后缀|保留初始结果，补充四类相同指令的匹配组，并校验留出与训练提示不相交。匹配组检验成对同批和打散的净效应|
|07 P1|定长、长度分布、样本池、空格、同批混合、事实混入、步数和学习率周期依次对照|raw、high、matched 保存每个种子每题实际输出、结束标志、目标数、损失和梯度范数。未达到复制要求|
|08 P1|保留 visible 和现有正式架构。K=128、gap=4 的诊断另跑 170 token 含背景复制前反向，检查索引梯度非零|tests/test_learning_audit.py 逐行覆盖 1、32、64、127、128、129、256、2048、12288 可见键和两种 gap。含真实筛选的诊断未用来更新权重。不能外推为完整配方训练通过|
|09 P1|短事实和复制不达标|不扩到长上下文训练，不开启跨段或区域加权默认项。已有本地 LCCC 与长文材料，无新增下载或扩盘需求|
|10 P0|scripts/formal_plan.py 只编译 D32 DSA 计划，另测微型模型分块更新与恢复|d32.json 和 d32.log，1,762,000,986 参数，34,359,738,368 token。单份 FP32 权重约 6.56 GiB，不含优化器、梯度、激活和发布副本。不构成真实容量或持久恢复验收|
|11 P2|原奖励隔离仅依赖精确键。nanochat/training_routes/admission.py、pipeline_audit.py 和 scripts/reward_train.py 增加 NFKC、礼貌词与标点变体、人工 semantic_cluster 交叉拒绝|tests/test_facts_review.py 检查同义改写和真实不同算式。tests/test_lifecycle_budget.py 与 test_group_advantages.py 复查继承、回放、隔离与零信号。仅摘要的外部头、无标注语义近重复及真实奖励差异未解决。不扩 RLVR、Agent 或自动迭代|
|12 P3|experiments/step_diagnostics_ab.py 对照关闭、逐组和批量回传诊断，保留现有实现|同初始权重、数据、六组 AdamW、每步探针。无生产速度承诺，详见性能段|

## 有效监督和覆盖

`experiments/facts_evidence.py` 取已在云端的 LCCC-Base 本地训练分片前 128 个合格对话的首轮，加上 v2 六类各 128 条样本。实测分词器掩码，生成组按 group_id 计文档，LCCC 按原会话索引计。后者与真实世界的来源文档并非同一概念。正式接口要求训练行有明确的 document_id，缺失时拒绝启用文档覆盖约束。

|计划|抽取次数|独立样本|独立文档或组|最高次数|与七等份的最大绝对偏差|
|---|---:|---:|---:|---:|---:|
|等样本基线|896|896|640|1|32.67 个百分点|
|原校准|1497|807|551|4|1.37 个百分点|
|固定 896 次的受限候选|896|856|614|2|28.47 个百分点|

用 21 档插值对比，强度 0.20 在样本与文档各覆盖 95%、重复最多两次、份额误差上限 0.32 的实验约束中误差最小。保留逐档失败原因。受限候选相对等样本基线仅减少 4.20 个百分点，和原校准的预算不同。没有验证下游任务保持率，不能推荐为默认。门槛用于冻结完整计划，不保证截断训练前缀也达到这些比例。能力保持仍需要共同父权重和统一评测门禁。

## 短文本与复制

D2、宽度 64、CPU FP32、AdamW、每批 8 条，测试专用字节分词器。仅诊断，不更换生产分词器、RoPE 或优化器。三个种子 42/43/44 共享一份留出，以下分母是题次，不等于相同数量的独立题。每个训练终态同时评测所有任务。严格要求答案和结束标记一致，按参考答案 token 数含结束标记设生成上限。错误样例及生成 ID 在 JSON 的 predictions，trace 依次为步数、损失、裁剪前梯度范数、学习率和监督 token 数。没有把旧 D4 或原 276 条中文题的成绩拼入结果。

|条件|单实体|多实体|属性绑定|更新|干扰排除|交换后改答|交换两题全对|无关变化两题全对|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|纯复制 3600 步|2|1|0|0|1|41|0|0|
|混入事实 360 步|7|8|10|13|7|2|0|7|
|混入事实 3600 步|74|31|56|62|11|49|14|26|

每列分母 96。事实组用半批事实替换复制，更新步数相同但有效监督量不同。最后一行三个末步损失分别 1.3075、1.3305、0.9711，裁剪前梯度范数 1.300、2.186、2.176，另行稀疏反向的第一层 index_q 梯度范数 7.443、3.540、1.356。反事实成对正确分别为 1、4、9 对，种子波动大。原缺失题 96/96 有独有后缀，不能用于证明理解。

新增匹配题四类均使用相同后缀。每个种子两臂共享训练样本多重集、复制顺序、学习率和监督 token 数。打散 → 成组时，匹配多实体 19 → 11，匹配交换两题全对 3 → 0，匹配无关变化两题全对 14 → 8，匹配缺失 64 → 71。成组同批产生多项退化，不采纳。高一致性也可能来自恒定错误，需同时看成对正确。

训练长度 3–7 与 9–12，8 为插值，13 为外推。360/720 步八臂共 24 组，3600 步纯复制和含事实共 6 组，以及同预算成组消融 6 组，均未取得可靠复制。3600 步含事实组的 4、8、中文 8、13 均为 0/192，背景稀疏 8 为 0/24。例子为 seed 42 的 8SDJB510 只生成 01K874。阶段性低分无法判定长度、样本量、间距、批内混合或周期本身有害。未用该探针替代 Regex 13K、D4 或真实中文综合验收。

## 回归和九类历史风险

Linux CPU 主回归每个文件只分派一次，259 个测试文件均进入结果。合并 2686 通过、14 失败、309 跳过，子测试单列。这个计数对应优化器改动前的 6 组结果，最后加的两个定向用例与 GPU 专项另计。实验及 docs 测试 41 通过，BF16 的 unittest 另有 4 通过、1 跳过。新门槛定向 65 通过、4 跳过，A800 上 DSA 可见性、预检与诊断另跑 37 通过。分组和复测存在交集，不累加冒充独立覆盖。

11 个失败在 agent_environments、domain_curriculum、reward_system、git_snapshot、repository_task，均缺少 /usr/bin/bwrap。独立 unshare -Ur 也被容器拒绝，未改宿主权限或绕过隔离。另 3 个在 cpu_prefetch、stage_prefetch。实测 cgroup 上限 274341036032 B，空余约 18.5 GB，低于 20% 的压力线。生产预取此时走直接交付，队列水位测试期望 15 或 16，实测 0 或 1，另有满队列等待失败。重复执行同样失败，压力和非压力受控用例通过。不删除 203 GiB 的其他共享内存数据，不下调保护线。其余跳过原因逐项见 repeat 日志，含硬件、可选依赖和显式开关。

|历史风险|本轮检查和未覆盖范围|
|---|---|
|CUDA 异步及生命周期|A800 单卡更新与诊断，独立预取存在 3 项失败。多流与所有硬件组合未全验|
|数值稳定|FP64 对照、裁剪、非有限拒绝、Muon 分段摘要。见专项结果|
|训练正确性|BASE 轨迹、MID 产量、SFT 继承和回放、零信号均有测试，依赖沙箱的奖励执行仍阻塞|
|采样和边界|严格 EOS、短题插值与外推。生成已运行，能力未过|
|KV 与推理|CPU 引擎已纳入回归，未覆盖全量 GPU KV 路径|
|检查点恢复|四步连续与跨进程 2+2，保留原失败。仅限本次配置，未验证正式长跑|
|数据与分词器|清单、重放、语义交叉、监督掩码和真实 BPE 输入。无全面语义查重保证|
|分布式与优化器|CPU Gloo、跨 rank 提交覆盖、多阶段异常同步。未测多 GPU NCCL|
|性能与代码质量|实测训练步、哈希和原始日志。未确认正式训练吞吐提升|

## 诊断整步性能

小模型 D2、序列 64、每批 8，预热 10 步后计时 100 步，三组轮换顺序，6 个配对种子。只含训练计算和探针，数据预放，不含读盘或发布。逐组对照返回两项范数，批量路径还生成完整报告。每组验证相同初始权重、完整 loss 序列、末步梯度和参数哈希，逐组与合并范数一致。未把诊断耗时当作整步收益。

|设备及模式|中位 token/s|100 步秒数|进程 CPU|峰值已分配字节|末步 loss 中位|
|---|---:|---:|---:|---:|---:|
|CPU 关闭|28711|1.784|99.93%|不适用|6.243522|
|CPU 逐组|28863|1.774|99.93%|不适用|6.243522|
|CPU 批量|28588|1.791|99.93%|不适用|6.243522|
|A800 关闭|35719|1.433|99.97%|79892480|6.241688|
|A800 逐组|33887|1.511|99.98%|79902720|6.241688|
|A800 批量|33350|1.535|99.98%|79902720|6.241688|

A800 批量相对逐组吞吐低约 1.58%，CPU 低约 0.95%，两平台各仅 2/6 次领先。A800 全过程 116 次设备利用率采样平均 16.4%，没有逐组切分。小负载及每步采样不能代表生产低频诊断。无证据支持扩大使用。

## 恢复的故障边界与修改

1. 历史 `/hy-tmp/lifecycle.9UW8xW/diag_gpu/original` 的每步 12 个梯度、18 个优化器张量、13 个模型张量逐字节比较。第 1/2 步一致。第 3 步观测输入、损失、随机状态与梯度一致，状态 10 的 second_momentum_buffer 已差 8.84756446e−9，MLP c_proj.weight 也已差 6.45741238e−10。第 4 步梯度不同，权重最大差 3.72529030e−9。resume.json 包含原始文件 SHA256 和所有差异。
2. 同规格 A800、FP32、D1、上下文 8、SDPA、禁 CUDA Graph。使用 BASE 入口、真实更新和跨进程停训，测试夹具沿用小分词器和数据，优化器在夹具关闭模型编译前导入。普通模式 MHA 再现第 3 步分歧，二阶矩最大差 6.17e−7，DSA 通过。现有 NANOCHAT_STRICT_REPLAY=1 对两者都通过，不重复实现。现象与历史同位，误差值不相同。
3. 在额外的跨进程对照中记录每步 3 组的准备、极分解、方差缩放、参数更新的张量输入与输出 SHA256。两次原实现均在第 3 步、第 29 次调用首先不同，形状 [1,64,256]。进入 nanochat/optim.py 的 _prepare_fp32 前，梯度、动量与系数逐字节相同。其输出动量一致，准备后的工作张量已不同。二阶矩是下游观测点。trace_static 名称的第一次替换因 CRLF 没有命中，static.diff 为空，作为重复基线保留，实际静态候选是 trace_fixed。
4. 仅改变此处 torch.compile 的 dynamic 参数。原 None 自动策略还在同一 GPU 测试序列中失败于 test_determinism。False 固定形状虽使 4 与 2+2 一致，但分块 SVD 对照的第 3 步参数相对误差 1.11586e−5 超过原限值 1e−5，淘汰。True 从首次编译即请求动态形状，避免让准备步骤依赖自动特化历史。在同一组 GPU 测试中 94 通过，MHA 追踪 48/48 调用的输入与输出摘要均一致。只保留 True。未改动 _scale_fp32、Muon 数学公式、容差、学习率或检查点字段。本次定位到函数与编译策略，尚未隔离具体的编译器指令或归约内核。

## 复现

原始包在新目录解压，执行 `sha256sum -c cpu.sha256` 与 `sha256sum -c gpu.sha256`。CPU 包包含变更前后若干版本的源文件压缩包，GPU 包的 replay_source.sha256 指向最终 dynamic 版本、原 tip 和被淘汰的 fixed 副本。请使用对应版本或当前报告指明的源摘要。不要将整个旧源码包解压到工作树。以下命令在隔离副本和空输出目录运行，GPU 仅在空闲时单独运行。实验脚本默认使用云端的分词器和 LCCC 路径。

```bash
export PYTHONPATH="$PWD:$PWD/data" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export UV_PROJECT_ENVIRONMENT="$VIRTUAL_ENV" NANOCHAT_4060_PYTHON="$(which python)"
export NANOCHAT_OFFLINE=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled NANOCHAT_DTYPE=float32
export CUBLAS_WORKSPACE_CONFIG=:4096:8 NANOCHAT_RUN_SFT_TRAJECTORY=1
export CUDA_VISIBLE_DEVICES=''
python -c 'from experiments.cloud_validation_20261225.diagnose import shortcut,boundary;import json; print(json.dumps({"shortcut":shortcut(),"mid":boundary()}))'
python -m pytest -q --tb=short -rfEs tests/test_facts_review.py tests/test_gpu_four_replay.py tests/test_lifecycle_budget.py tests/test_formal_plan.py tests/test_learning_audit.py data/tests/test_capability_tasks.py tests/test_training_optimization.py::test_freeze tests/test_prefetch_budget.py
# 每组用独立副本，列表来自 CPU 包
for i in {0..5}; do python -m pytest -v --tb=short -rfEs $(cat ../shard$i.list); done
python -m pytest -q --tb=short -rfEs experiments/ar_lab experiments/text_lab experiments/text_skills docs/audit_20261215/test_audit.py
python -m unittest -v experiments.bf16_feasibility.tests.test_precision
python -m scripts.formal_plan --depth 32 --attention dsa --output ../d32.json
python -m experiments.facts_evidence ../shares.json
python -m experiments.facts_evidence ../resume.json --trajectory /hy-tmp/lifecycle.9UW8xW/diag_gpu/original
for s in 42 43 44; do
  python -m experiments.facts_ablation ../raw --seed "$s"
  python -m experiments.facts_ablation ../high --seed "$s" --steps 3600 --arms facts mixed
  python -m experiments.facts_ablation ../matched --seed "$s" --steps 3600 --arms shuffled_facts paired_facts
done
python ../review_metrics.py
python -m experiments.step_diagnostics_ab ../bench.json
export TORCHINDUCTOR_COMPILE_THREADS=1
CUDA_VISIBLE_DEVICES=0 NANOCHAT_TEST_GPU_FOUR=1 python -m pytest -qs --tb=short tests/test_gpu_four_replay.py
CUDA_VISIBLE_DEVICES=0 NANOCHAT_TEST_GPU_FOUR=1 NANOCHAT_TRACE_MUON=1 python -m pytest -qs --tb=short 'tests/test_gpu_four_replay.py::test_gpu_four[mha]'
CUDA_VISIBLE_DEVICES=0 python -m pytest -q --tb=short -rfEs tests/test_optim.py tests/test_muon_a800_audit.py tests/test_muon_chunk_oracle.py tests/test_optimizer_numeric_audit.py tests/test_d32_preflight.py tests/test_learning_audit.py tests/test_update_diagnostics.py
CUDA_VISIBLE_DEVICES=0 python -m experiments.step_diagnostics_ab ../cuda_bench.json --device cuda
```

严格模式单独导出 NANOCHAT_STRICT_REPLAY=1 后重复 GPU 四步用例，普通模式需要取消该变量。实测自动化顺序与空闲检查保留在 GPU 包脚本中。预检没有调用正式训练启动器。

## 最终证据与放行判断

[A800 原始包](../../outputs/facts-review-Ev9Egm-gpu.tgz) SHA256 为 `647ab2ca643fc9716eee065a49b96710e7415d057e3e721bee9677745ad3d7e8`。191 个条目由 gpu.sha256 校验，含各版具体配置和差异、每步观测、分段哈希、完整测试日志和最终源码。优化器最终文件 SHA256 为 `db2be35509ee95d153c0a839737a43b539e6326294e1186645a05056c9037123`。GPU 诊断测试曾在其他任务占用设备时被自动审批拒绝，实际测试在检查空闲后才启动。其他作业可自行重新占用设备，未独占 GPU。日志保留未通过空闲检查的尝试。

优化器单独的整步对照见 optim_ab.py 和 ab_tip、ab_fixed、ab_dynamic 三个 JSON。D1、宽 64、序列 8、批量 8，setup_optimizer 使用 Muon 与 AdamW，10 步预热后连续 5 个窗口各 50 步。单次顺序测量，不同进程间可能复用编译缓存。诊断代码的 6 种子统计不可用于这个对照。

|编译方式|前 10 步秒数|后续 50 步中位秒数|中位 token/s|峰值分配字节|末步 loss|
|---|---:|---:|---:|---:|---:|
|原自动|11.900|0.901|3550|68781056|3.94947e−5|
|固定，已淘汰|6.061|0.776|4124|68781056|3.96530e−5|
|最终动态|6.982|0.803|3984|68781056|3.95767e−5|

进程 CPU 都约为单核的 100%，这项未单独采集 GPU 利用率。动态组较原版单次吞吐高约 12.2%，缓存、顺序和样本量不足以确认普遍提速。末步权重、梯度的哈希分列记录，跨版本训练发生数值变化。选用依据是相同版本恢复与原精度门槛均达标。最终版 GPU 的 94 项记录为 dynamic-gate.log，非追踪复测见 check_dynamic.log。未将优化器修改推广为多机、混合精度或全部形状的逐位保证。

**最终状态为 BLOCKED。** 现有测试确定了工程改进，未证明中文通用问答、共同权重下的多任务保持、真实稀疏复制和长度外推达到要求。既有 276 题、D4 正式配方、多机恢复、不同规模对照及 D32 持久发布仍未在本轮完成。没有启动长上下文扩训或 D32 正式训练。
