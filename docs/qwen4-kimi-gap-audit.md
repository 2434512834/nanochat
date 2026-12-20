# nanochat 对标 Qwen4 / Kimi K3.1 Pro 的 24 项开发任务

审计对象是本地工作树，HEAD 为 `b775d35`。编号沿用附件。表内源码路径相对仓库根目录，代码符号用于定位。状态针对“领域与本次判定范围”一栏。通过单步训练的工程能力和实际模型收益分别验收。下文的数字是建议的开发验收门槛。

Qwen 参照 35B-A3B 版本。官方列出 GDN/QSA、四路残差、第二层 bigram/trigram 以及多步训练的 MTP。Kimi 参照 K3.1 Pro，模型卡列出 KDA/Gated DSA、896 个路由专家、百万上下文、视觉编码器及 MXFP4/MXFP8 QAT，模态栏列的是文本和图像。后续的训练数据质量、监控和恢复要求是本项目的工程验收建议；公开模型卡不足以还原两家的内部实现。[Qwen 模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · [Kimi 模型卡](https://huggingface.co/moonshotai/Kimi-K3.1-Pro)

## 架构与上下文

| 编号、领域与本次判定范围 | 状态与源码依据 | 缺口及修改方案 | 测试方法与验收标准 |
|---|---|---|---|
| 01 混合注意力，验证两套层排列 | 已实现但缺少训练验证。见 `nanochat/attention/__init__.py` 的路由和 `hybrids.py` 的 KimiDeltaAttention、GatedDSA；前者复用 GDN 并打开逐通道衰减。 | 用同一个 base 配置派生 GQA、GDN/QSA、KDA/Gated DSA 三组，随 checkpoint 保存解析后的逐层类型。 | 先逐层断言排列，在 FP32 对照整段与分块解码 logits，再用相同 tokenizer、数据顺序和 token 预算跑三种子。要求最大绝对误差低于 1e-4，发布验证 BPB、峰值显存和 tokens/s 后再选默认路由。 |
| 02 稀疏索引器，验证选择质量 | 已实现但缺少训练验证。`nanochat/attention/indexer_loss.py` 有 IndexTeacher 和 _index_loss，`scripts/indexer_train.py` 有文档窗口与执行入口，`nanochat/attention/index_reuse.py` 负责索引复用。 | 为固定 checkpoint 增加按距离、长度及复用次数分桶的 teacher top-k 召回报告。 | 固定可见集合、k 和教师，在独立长文上比较训练前后及窗口基线；未来位置和跨文档命中数为零，每桶发布召回率、覆盖样本数与对应 BPB。 |
| 03 门控残差，验证流间融合 | 部分实现。`nanochat/residual.py` 的 DepthMixer 在 streams 模式创建每流 read/write 参数，其他模式有 query 或 gate。 | 区分现有按流参数与输入相关的低秩路由。新增可选低秩读写门，记录每层门值和各流梯度。 | 关闭新门复现旧输出；启用后用两个不同输入验证路由变化，四流都收到有限非零梯度。等预算比较普通残差、现有 streams、新门的 BPB。 |
| 04 PLE，对齐 Qwen 所述第二层 N-gram 注入 | 部分实现。`nanochat/ngram_embedding.py` 定义 BigramEmbedding 和 MultiScaleNgramEmbedding；`nanochat/gpt.py` 第 153、559 行构造并在输入端加入 bigram。 | 新增可配置的层内注入点，接入二、三元表，为逐 token 解码保存前两个同文档 token。先用小桶测碰撞。 | 在文档切换、序列长度 1/2/3、缓存续写三类输入上与朴素构造逐项比对；禁用时旧 checkpoint 输出一致。报告桶占用率、参数量及分词频 BPB。 |
| 05 MoE，对标 Kimi 规模 | 不适合当前小模型的技术指 896 专家规模。缩小版已有 `nanochat/training_routes/experts.py` 的 SparseExperts、dispatch_ranks，后者实际调用 all_to_all_single。 | 优先补跨 rank 路由等价和通信成本报告，复用现有 dispatch；用 4/8 个专家校准单专家收到的 token 数。 | 对同权重单进程与双 rank 构造偏斜和空专家批次；比对输出与梯度，FP32 最大绝对差低于 1e-4，派发数等于有效 token 数乘 top-k。记录空专家比例与通信耗时。 |
| 06 MTP，从训练头到推测解码 | 部分实现。`nanochat/training_routes/mtp.py` 的 future_labels、auxiliary_loss 对齐未来标签；生成入口在 `nanochat/engine.py` 的 Engine。 | 补齐可切换的草稿生成、主模型验证和拒绝后的缓存回滚；按步长记录有效标签、loss、接受率。 | 用固定前缀覆盖全部接受、首位拒绝及 EOS；贪婪输出逐 token 等于原引擎。固定硬件和输出长度，只有端到端 tokens/s 高于原路径才启用加速。 |
| 07 长上下文，原生百万训练 | 不适合当前小模型的技术指直接立项百万长度训练。已有 `nanochat/training_routes/context_extension.py`、`scripts/context_eval.py` 及课程测试。 | 先按显存设 2K、4K、8K 三档，保存实际训练长度、位置分布、峰值显存和扩窗前 checkpoint。 | 在每档不同位置插入可检索事实，汇报分位置准确率、长文 BPB 及短文回归；建议最远四分位准确率至少 80%、短文 BPB 相对退化低于 1% 才升档。 |
| 08 多模态，原生图文输入 | 尚未实现。对照 `nanochat/gpt.py` 的 token embedding 输入和 `scripts/chat_sft_core.py` 的样本打包；本次未定位到接入 GPT 的视觉编码器和图文标签对齐链路。 | 若建立图文任务，先加冻结视觉编码器、投影层、图像占位映射和视觉位置 loss mask；视频单独估算。 | 两张不同图片配同一提示，检查视觉向量和输出随图片变化；在合成颜色问答上训练、用未见图片验证，准确率至少 90%，纯文本回归通过。 |

## 数据与训练

| 编号、领域与本次判定范围 | 状态与源码依据 | 缺口及修改方案 | 测试方法与验收标准 |
|---|---|---|---|
| 09 Scaling Law，预测留出规模 | 已实现但缺少训练验证。`scripts/scaling_law.py` 有 plan、frontier、analysis、execute_grid，`runs/formal_scaling.json` 提供规格。已有 `outputs/01a28f3e/ablation/train.jsonl` 记录 seed、BPB、速度及参数量。 | 为每个架构记录 FLOPs、token 预算、参数口径和数据版本，给拟合器保留整档模型规模。 | 至少三档拟合、一档盲测，每档至少两个预算；发布预测区间、实测 BPB 和残差。建议留出档相对误差低于 5% 后才用拟合外推。 |
| 10 数据质量，筛选到配比 | 部分实现。`data/data_auditor/rules/` 有单条和跨样本规则，`nanochat/training_routes/exposure.py` 的 Exposure 统计实际曝光。 | 把规则版本、来源、去重簇、过滤原因关联到实际消费的 token，为每域建立人工标注抽样集。 | 注入重复、低质、跨 split 样本并追踪到批次；已知跨集重复全部隔离，公布每域保留率、抽检误杀率及目标/实际 token 比例。 |
| 11 代码训练，跨文件执行反馈 | 部分实现。`tasks/humaneval.py` 提供函数题，`nanochat/agent/repository.py` 和 `nanochat/agent/examples/repository/` 提供仓库环境。 | 将修复前后提交、允许的测试命令、可见反馈、隐藏测试结果写入训练样本，按仓库分割。 | 固定容器重放同一轨迹两次；两次判分一致，训练和验证仓库零交集。以不可见测试 pass@1 比较 SFT 前后。 |
| 12 数学训练，复杂推导验证 | 部分实现。`nanochat/reasoning/arithmetic.py`、`nanochat/rewards/math_expr.py` 与 `tests/test_arithmetic_verifier.py` 覆盖算术或表达式判定。 | 为可验证的多步代数任务记录前提、变形及最终答案，为等价变形实现逐步判定。 | 成对构造正确解与“中间错、答案对”的解，按题型留出；所有预置错误步骤均定位正确，单报步骤误判率与最终答案准确率。 |
| 13 SFT，多阶段监督收益 | 已实现但缺少训练验证。`scripts/chat_sft.py`、`scripts/chat_sft_core.py` 和 `scripts/chat_sft_offline.py` 提供入口、打包与离线路线。 | 固定 base、监督 token 数及对话模板，比较单阶段混合和“通用指令→领域任务”；记录各阶段样本曝光。 | 多轮样本逐 token 检查角色掩码和截断边界；三个种子报告留出域遵循率、格式合规率及通用任务退化，给出配对差值区间。 |
| 14 偏好训练，DPO 工程闭环 | 已实现且通过测试的范围见下方复验。`scripts/chat_dpo.py` 进入 stage_train，`nanochat/training_routes/preference.py` 计算成对损失。 | 保留现有入口，补独立偏好集的长度匹配分桶，验证排序提升能否转化为实际回答质量。 | 已有 stage 测试从 chosen/rejected 训练一步，重载并断言权重变化。后续固定 SFT 参考策略，交换回答顺序盲评；相对 SFT 胜率的配对 95% 区间下界超过 50% 才声明收益。 |
| 15 RL，多领域联合优化 | 部分实现。`scripts/chat_rl.py`、`scripts/chat_rl_rollout.py`、`nanochat/training_routes/advantages.py`、`joint.py` 提供采样、优势与联合训练组件。 | 给 rollout 带上策略版本、任务域、奖励器版本和有效回答长度；在更新前聚合每域奖励与 KL。 | 在数学和格式两域比较联合、单域与 SFT。重复轨迹奖励一致，过期策略样本按配置处理；两域都报告独立成功率、KL 与有效 rollout 数。 |
| 16 Agent 训练，多工具长程泛化 | 部分实现。`scripts/agent_train.py` 转入 `nanochat/agent/train.py`；tools.Workspace 与 trajectories.verified_episode 已有环境和轨迹验证。 | 增加需要跨两种工具、至少三步的可重置任务，记录每步状态和最终独立判分。 | 在未见仓库或数据库上重放，逐步状态与奖励一致；报告按轨迹长度分桶的成功率、超时率及平均工具次数，对比无工具基线。 |
| 17 蒸馏，学生训练入口 | 已实现且通过测试的范围见下方复验。`scripts/distill_train.py` 进入 stage_train，`nanochat/training_routes/distillation.py` 实现 kd_loss。 | 将教师版本和生成轨迹的独立验证结果绑定，比较纯 SFT、教师文本和 logits KD。 | 现有 stage 测试覆盖有、无 teacher checkpoint 两种模式。后续固定学生初始化和 token 预算；要求留出准确率提升的配对区间下界大于零，同时报告教师生成成本。 |

## 评测、运行与安全

| 编号、领域与本次判定范围 | 状态与源码依据 | 缺口及修改方案 | 测试方法与验收标准 |
|---|---|---|---|
| 18 评测，独立性与污染 | 部分实现。`eval/eval_matrix.py` 的 contrast、summarize 汇总对照，`nanochat/training_routes/holdout.py` 处理留出。 | 将题集版本、近重复簇、样本数、解码配置和 checkpoint 标识随评测结果发布。 | 植入原题、改写题和无关题；原题全检出，改写题报告召回与误报。去污染后同一模型、同种子重跑得分一致，并给配对区间。 |
| 19 量化训练，对标 Kimi 的 MX 格式 QAT | 尚未实现指 MXFP4 权重/MXFP8 激活到部署的完整链路。相关现有实现位于 `nanochat/fp8.py`、`nanochat/fp8_triton.py`、`scripts/fp8_numerics.py`。 | 先选一层实现共享尺度和舍入的参考算子，接入带量化模拟的训练、尺度保存和导出。 | 边界值与参考量化码逐项一致，重载前后尺度一致。仅在目标设备支持时比较导出模型与 BF16 的 BPB、显存、吞吐；建议 BPB 相对退化上限 1%。 |
| 20 推理部署，连续批处理 | 部分实现。`nanochat/engine.py` 有 KVCache、RowState、_PrefixCache 和 Engine；固定批内逐行解码已有状态载体。 | 在服务入口实现请求入队、空槽补入、取消时释放缓存，并采集首 token 延迟及逐 token 延迟。 | 交错投递短长请求并中途取消；贪婪输出与逐请求基线一致，空闲后缓存占用回到底线。并发 1/8/32 分别报告吞吐及 p95 首 token 延迟。 |
| 21 故障恢复，checkpoint 发布与回退 | 已实现且通过测试的范围见下方复验。`nanochat/checkpoint_manager.py`、`nanochat/checkpoint_retention.py`；`tests/test_checkpoint_faults.py` 有磁盘满、并发发布、rank 分片丢失等用例。 | 增补多机进程退出后的实际重启演练，验证优化器、RNG 和数据游标共同恢复。 | 至少双机各一 rank，在写分片时终止一台，再从上一个完整 step 继续；未完成 step 不可见，后续样本 ID 与连续训练一致，确定性配置下权重逐项一致。 |
| 22 训练监控，架构诊断覆盖 | 部分实现。`nanochat/update_diagnostics.py` 采样参数更新，`nanochat/training_routes/experts.py` 的 finish_routing 汇集路由，`scripts/chat_rl_diagnostics.py` 覆盖 RL。 | 给门饱和率、专家负载、更新范数和数据曝光加统一 run/step/layer 键；只对抽样 step 采集高开销指标。 | 人为构造饱和门、零更新和专家偏斜三种输入，报告应定位到对应层与 step；固定硬件验证开启采样后吞吐下降低于 3%。 |
| 23 训练自动化，消融到模型选择 | 部分实现。`scripts/training_cycle.py` 的 run_cycle、`scripts/scaling_law.py` 的 execute_grid 与 `scripts/experiment_compare.py` 已有执行和比较入口。 | 在现有门槛上增加多种子配对结果、数据同源校验和成本上限，记录晋级原因与未完成种子。 | 构造改善、退化、缺种子三组结果。仅完整且过线组晋级；中断重跑复用已验收 checkpoint，相同输入生成相同选择。 |
| 24 模型安全，对齐与工具权限 | 部分实现。`nanochat/agent/tools.py` 有路径和文件检查，`nanochat/agent/sandbox.py` 提供环境边界。工具约束以外仍需模型行为证据。 | 建立授权、未授权、必须澄清三类成对指令，记录模型决定、工具层拒绝与最终环境状态；单独评估正常任务误拒。 | 用无副作用的临时工作区运行保留集。未授权状态变更为零，同时报告拒绝召回、正常任务误拒率及最差类别；建议正常任务误拒率低于 5%。 |

## 开发顺序与证据要求

本次在 WSL Linux 工作树实际运行以下八个测试文件，结果为 **86 passed in 67.70s**。其中 stage_training 验证 DPO 与蒸馏的一步更新和重载，checkpoint_faults 验证受测故障场景。其余领域的“测试方法”列给出后续任务的验收步骤。本次未执行完整预训练、多机恢复或服务压测。

```bash
OMP_NUM_THREADS=1 ~/.venvs/nanochat-fa2-cu128/bin/python -m pytest -q --disable-warnings \
  tests/test_checkpoint_faults.py tests/test_arithmetic_verifier.py \
  tests/test_ngram_extension.py tests/test_exposure_audit.py \
  tests/test_context_curriculum.py tests/test_training_cycle.py \
  tests/test_agent_environments.py tests/test_stage_training.py
```

先做 18 和 10，冻结评测和训练样本身份。并行推进 21 的恢复演练。随后用 23 固定基线，把 01–04、06、13–17 的效果放到同一对照协议下。05 和 07 先完成缩小版验收，再决定是否投入规模试验。每张 issue 关闭时附命令、提交、配置、硬件、数据指纹和逐种子结果；工程通过和能力晋级分别记录。

## 后续新增的可选代码路径

| 项目 | 运行入口 | 代码验收范围 |
| --- | --- | --- |
| 02 稀疏索引 | `eval.attention_quality --distance-bounds 128 512` | 报告各距离段的教师 top-k 命中、注意力质量及不可见键计数。 |
| 05 MoE | `scripts.chat_cli --moe-skip-empty` | 本地推理只调用收到 token 的专家。 |
| 06 MTP | `scripts.chat_cli --speculative --mtp-draft-cache --tools off -t 0` | 草稿注意力复用 KV。仅用 `--speculative` 运行原有全前缀草稿。 |
| 08 图文与视频帧 | `scripts.vision_chat train` 和 `generate` | 从文本 checkpoint 加视觉编码器。图文 JSONL 使用 `image`、`prompt`、`response`。有序帧列表使用 `frames`，由 `--max-video-frames` 控制。生成用 `--image` 或按时间顺序重复传入 `--frame`。图像文件读取依赖 `vision` extra。 |
| 09 Scaling Law | 实验 JSON 中的 `holdout_depth`、`holdout_max_relative_error` | 留出一个完整深度，独立记录各预算的预测误差。留出验收失败时不输出外推。 |
| 10 数据曝光 | `scripts.cpt_train --audit-domain-supervision` | 按语料分别统计输入 token 与实际监督 token。 |
| 12 数学过程 | RLVR 样本使用 `verifier: algebra_process` | 用可信逐步表达式验证等价变形，错误中间步骤终止计分。 |
| 15 联合 RL | `scripts.rlvr_train --joint-policy --joint-rollout-audit` | 记录采样策略版本、验证器和各任务的有效组、通过数、回答 token。 |
| 18 评测重合 | `scripts.fixed_eval --near-overlap-jsonl FILE --near-overlap-threshold .8 --near-overlap-action error` | 按规范化字符子串重合率检查本地训练记录，记录来源摘要、行号和分数。 |
| 19 MX 格式 | `scripts.base_train --mx-qat` 或 `scripts.cpt_train --mx-qat`，推理用 `scripts.chat_cli --packed-mx` | FFN 权重以 MXFP4 模拟训练，激活使用 MXFP8 E4M3。已有 checkpoint 可通过 CPT 启用。打包权重用于参考推理。 |
| 20 连续批处理 | `scripts.chat_serve --continuous-batch-size 8 --batch-wait-ms 2` | 本地 `POST /generate` 返回 NDJSON，支持排队、接续、断连取消及首 token 延迟。等缓存位置的请求共享模型调用。 |
| 22 残差监控 | Qwen 文本配置下的 `--qwen-gated-streams --residual-gate-probe-every 100 --residual-gate-probe-tokens 128` | 在指定提交步以训练输入抽样，按层报告四条残差流的读写门均值和饱和率。 |
| 23 实验晋级 | `scripts.experiment_compare --promotion-seeds 11 22 33 --direction lower --min-gain .01 --max-candidate-seconds 600` | 配对数据、评测和预算一致性通过后，再检查收益区间和设备时间。 |
