# 纯文字模型训练生命周期审计

**基线 FAIL，六项故障已修复并通过定向复测，完整正式训练尚未验收。** 本地实现有随机初始化、分词器训练、预训练、继续预训练、指令微调、偏好训练、奖励建模、可验证奖励强化学习、蒸馏、评测和推理。SFT 断点调度和 CPT 周期验证均在 WSL CPU 小模型上恢复了连续训练轨迹。严格评测新增跨分区精确指纹检查。详见[修复结果与剩余风险](#修复结果与剩余风险)。

## 边界与读法

- 依据为本地 `D:\Python\nanochat` 的文本训练路径。按用户要求不检查版本库。先读 `docs/regression-audit-policy.md` 与历史审计摘要，再查入口、实现、配置和回归。记录的 SHA-256 前 16 位为 `scripts/base_train.py DE878C76EF1A8A4A`、`scripts/stage_train.py FC0865957F2CFA78`、`scripts/chat_sft.py 4A89952045A22A70`、`scripts/chat_rl.py 2E5271B9C55461B1`、`nanochat/tokenizer.py 154CCE1BD9EA0360`。行号对应审计时文件。
- 为便于复核，入口、阶段 01–14、L1–L6 的描述与行号保留修复前基线。修复后状态、代码定位与实测证据单列在文末。事前重点风险为输入身份变化、错误监督、跨阶段源选择、验证改变训练状态、恢复计数失配、评测集复用和工具介入。验收采用 WSL Linux 临时目录中的真实加载器、微型训练、控制组和失败条件探针，不改用户数据及既有 checkpoint。总套件通过、失败、跳过及硬件覆盖见 [总报告](LLM_FULL_AUDIT.md)。
- **实测**限定到写明的入口和参数。**接入**表示沿实际调用链确认，未声称所有设备或组合均已跑过。**独立**表示另有入口，需单独选择。**部分**说明有可用子集。**缺失**只针对原生文字主线。测试文件是覆盖定位，只有明确列出结果的执行才计作本次验证。评分与优先级见 [差距分析](../规划/LLM_GAP_ANALYSIS.md)。

## 从哪个入口开始

| 入口 | 源和输出 | 执行范围与限制 |
|---|---|---|
| `python -m scripts.stage_pipeline <manifest>`，版本 2 | `scripts/stage_pipeline.py:147–156,241–250` 分派给 `scripts/training_cycle.py:135–177`，在 `run_dir` 临时设置 `NANOCHAT_BASE_DIR`，冻结 `plan.json` | `validate` 第 29–93 行要求 tokenizer、BASE 起步，后续按第 18 行顺序选配。只允许 context、CPT、distill 重复。首次启动须用空运行目录。旧的 selection 或 final 会封闭训练。 |
| 同一入口，版本 1 | 已有 checkpoint 的目录、步数和 ID → 各阶段的输出目录 | `read_manifest` 第 25–115 行，`run_pipeline` 第 157–238 行。支持 CPT、distill、DPO、RLVR，agent/joint 会映射至 RLVR。formal 要求主验证门槛，强制数据检查，执行前查交叉泄漏，执行后重新核验来源、输入和教师。diagnostic 可不设门槛。 |
| `scripts.base_train`、`scripts.chat_sft`、`scripts.chat_rl` | 原生 BASE、SFT、单任务 RL 各有独立保存与恢复逻辑 | 单阶段可直接运行。SFT 使用 `--resume-step`，另两者使用 `--resume-from-step`。单任务 RL 需可追溯的 GSM8K 留出证据。 |
| `scripts.mid_train` | 指定源模型、回放、七阶段配方 → `pipeline.json` | `scripts/mid_train.py:52–75` 不带 `--execute` 仅编译。版本 2 有 `mid_training` 时会自行插入，无需预先再执行。 |
| `scripts.post_train.run` | 独立单设备接口，`--source/--output/--valid/--general` | `scripts/post_train.py:42–75,83–181,216–251` 有另一路 CE、KD、DPO、通用集 BPB 与恢复契约。与 `stage_train` 不能混用 CLI、优化器状态或指标。 |

版本 2 的主线由 `scripts/training_cycle.py:168–239,243–298,300–397` 落地。

1. 展开可选 MID，审查原生后训练源、回放和开发题，缺 tokenizer 目录时启动训练，随后做一次中英文往返。已有目录走 `get_tokenizer`，不会自动重放 `tok_train --verify-sampled-stream`。
2. BASE → 可选 indexer → CPT/MID 或 context → SFT → 可选 cold_start、distill → 可选 RLVR、joint、agent → 可选 DPO。cold_start 以 distill 实现，context 以 CPT 实现。joint 名称本身不打开联合控制，仍需配置 `--joint-policy` 和任务。agent 注入 `--require-agent-steps`。这个顺序描述调度器的语法，算法上不要求同时运行所有阶段。
3. `train_direct` 负责 BASE/SFT。indexer 有独立分支。其他原生阶段由第 338–365 行生成单阶段版本 1 formal 清单，必要时训练奖励头。下一阶段读取通过评测的 `previous`。可选阶段只有在明确被门槛拒绝时才可跳过，异常并非通过。
4. `promote` 运行固定开发套件、可选能力矩阵、上下文检查，写 `decision-*.json`、`promoted.json` 与 `best.json`。前者记录最近通过的候选，后者按开发套件均值排序。配置自改进时还可运行 `scripts.self_improve.run`。严格模式另产出 `training_candidates.json`，后续独立选模和终测。
5. `runs/formal_cycle.json:23–76,78–189,190–208` 选择 tokenizer、BASE、indexer、SFT、cold_start、joint、agent，外插 MID，启用 continual、修复和 strict。该配方不含 DPO。 `runs/training_cycle.example.json:102–129,146–189` 是另一条包含长上下文、蒸馏、RLVR 和 DPO 的配方，存在下述 L3。配置写有路径与目标步数不能证明产物已存在。

## 阶段 01–05 · 从原始文本到训练序列

| 阶段与状态 | 入口 → 实现 → 产物 | 已核对的限制与验证 |
|---|---|---|
| 01 采集，部分 | `data/cli.py:142–166,245–265` 的 inspect / validate / convert → `data/dataset_reader.py:21,38–109`。本地 TXT、JSON、JSONL/NDJSON、CSV/TSV、Parquet、XLS/XLSX。转换器 `data/parquet/convert_to_parquet.py:352–429,554–676,695–770` 记录源 SHA-256、样本与分片身份，经暂存目录发布。 | `nanochat/dataset.py:63–123` BASE 直接消费本地 Parquet。目录可分 train/val/test，平铺目录按文件名留最后一片作验证，不能据此声称已有独立 test。输入格式测试见 `data/tests/test_data_reader.py`、`test_data_converter.py`。 |
| 01 Hub/HTTP，独立 | `tasks/common.py:54–142 load_hub_dataset` 从 HF 的 Parquet 接口取清单，用锁、临时文件、fsync、replace，最后写 cache_version=1 清单。SmolTalk、GSM8K 等任务会调用。 `nanochat/common.py:225` 另有 HTTP 下载工具。 | Hub 的 Content-Length 在第 89–91 行用于空间预算。清单含数据集、子集、split 和文件名，缺源 revision 与预期分片哈希。失败后重启不会按 HTTP Range 从字节偏移续传，缺清单会重新下载。下游本地指纹能发现之后的变化，不能证明首份下载与上游发布版本一致。未实际联网下载。 |
| 02 清洗，部分 | `data/dataset_reader.py:64–83,111–125,160–182` 处理编码、孤立代理项和空值。 `_convert_file` 第 373–419 行区分致命读取失败和可追踪拒绝。 `data/parquet/quality.py:98–131` 检查字符长度、替换符和控制字符比例。 | `data/data_auditor/` 可另做规则审计。 `scripts/tok_train.py:186,224–244` 统计来源、语言标签与未标注字符类别。未见把通用语言分类器、语义垃圾过滤、自动乱码修复或训练出的质量头普遍用于 BASE 收样。规则拒绝量应按域审核。 |
| 02 去重和泄漏，接入与独立并存 | `_choose_split` 第 342–349 行对组或文本稳定分片。 `_audit_exact_duplicates` 第 480–553 行按规范化哈希查重，可选择移除。 `quality.verify_manifest` 第 157–201 行核对分片集合、大小、摘要与审计文件。 | `data.cli near-duplicates --full-scan` → `quality.py:288–409` 采用字符 5-gram Jaccard 的全扫描路径，默认阈值 0.85。 `split-audit` 第 432–607 行检查分组和复核决策，范围不足可返回 needs_review。试扫、全扫、人工裁决是三类证据。BASE 不自动执行完整近重复流程。 |
| 03 处理与打包，接入 | `scripts/base_train.py:507–531,1011–1053` → `nanochat/dataloader.py:746–855,988,1214–1232,1328–1416`，按 rank 取数据，以 BOS 标记文档，保留缓冲、尾段与重叠信息，形成长度 T+1 的行，输入取前 T 项，标签取后 T 项。 | 独立文档新训默认开启，位置重置默认关闭。重叠前缀、填充及跨文档边界标签置 -1，document_ids 传给模型。连续模式允许上一文档预测下一 BOS。无单独强制每篇末尾添加聊天 EOS 的逻辑。覆盖见 `tests/test_document_boundaries.py`、`test_dataloader_resume.py`。 |
| 04 数据配比，部分 | tokenizer 可按来源或域分配字符配额。BASE 通过多目录、打乱、长文与公平打包控制曝光。SFT 的 `scripts/chat_sft.py:604–621,755–774` 支持任务重复与冻结采样配方，`nanochat/mix_calibration.py:93–126,185–270` 生成、核验并实现加权索引。 | `scripts/stage_train.py:65–83,367–377,515–551` 可按步调权、回放、课程和自适应任务采样。 `nanochat/training_routes/sampling.py:10–51` 有 uniform、length、hard，fair 另走队列。权重是抽样概率或排队份额，不能直接换算成有效监督 token 比例。未见统一接到 BASE 的按域温度采样开关。 |
| 05 Tokenizer，接入 | `scripts/tok_train.py:115–158,175–224,298–312,334–424` → `nanochat/tokenizer.py:230–252 RustBPETokenizer.train_from_iterator`。默认目标 32,768，字符上限 20 亿，每篇 10,000，seed 42。Rust BPE 学习合并，tiktoken 编解码。 | `nanochat/tokenizer.py:42–56,178–191,328–421,470–536` 校验 Unicode、词表与快照，支持字节与流式解码。训练检查中英文、数字和 emoji 往返，清单记录实际词数、训练流 SHA-256、采样策略、版本。未见原生 Unigram、WordPiece 训练路线，无须同时补齐。 |

**两道容易混淆的检查。** `nanochat/dataloader.py:602–710` 校验有清单的数据字节，严格开关可阻止跨 split 精确重复，必要时用 SQLite 先索引留出集再查训练集。 `scripts/base_train.py:489,1023` 的跨 split 拒绝默认关闭。 `scripts/pretraining_audit.py:32–77` 是另一项主动审查。应将多源精确去重与近重复范围、审批状态一起记录，不能从 SHA 相同推得语义去重完成。

**词表一致性。** `scripts/base_train.py:306–316,388–395,542–554` 从实际 tokenizer 取 `vocab_size`，恢复时读绑定快照。 `nanochat/gpt.py:171–181,514–520` 分配对齐后的物理行数，输出截回逻辑词表。本文微型 tokenizer 有 267 个 ID，模型打印补齐到 320。 `scripts/stage_train.py:224–254` 复查恢复和参考模型的词表、分词器 SHA-256。相同词表大小不能替代 ID 映射一致性。

## 阶段 06 · BASE 预训练与 MID 过渡

### 06A BASE，实测小模型

1. 新训练按 `scripts/base_train.py:551–565,603–631,731` 构建形状、确定批量及训练步数，进入 `GPT.init_weights`。 `nanochat/gpt.py:240–357` 明确初始化词表、投影与残差等参数，部分输出投影为零初值。训练无须预装语言模型权重。恢复则走 `load_checkpoint_with_tokenizer`。
2. 数据移位见阶段 03。 `scripts/base_train.py:1803–1811` 将 x、y 及可选文档 ID 交给图或模型。 `nanochat/gpt.py:514–520,694–818` 执行因果块、投影、截回词表和监督损失。标准目标为逐位置下一个 token 的交叉熵。填充、边界和可选 MTP 须分别审查。
3. `scripts/base_train.py:1849–1916` 汇总窗口，核对全局监督数，非有限或零目标抛错，按全局有效目标修正梯度。FP16 先 unscale，再跨 rank 同步溢出并按窗口重试。普通路径按成功步推进。学习率、梯度和优化器参见 [专项审计](LLM_OPTIMIZATION_AUDIT.md)。
4. 第 1443–1522 行做验证、CORE 与采样，频率受参数控制。第 1535–1646 行绑定训练状态并保存。第 1924–1927 行抽样核对参数更新。按预算结束、验证和采样均须区分。 `tests/test_raw_to_weights.py:15–71` 的原料→权重→继续训练覆盖比单算子检查更强。总报告还记录一次 20 步 CPU BASE 接 3 步 SFT 的实测。

### 06B MID/CPT，接入，周期验证有失败反例

- `scripts/mid_train.py:10–49 compile_plan` 按 knowledge、math、code、logic、instructions、long、fusion 固定顺序生成阶段，支持 CE、FIM、KD，各阶段有回放和主验证损失最大增幅约束。 `runs/mid_training.json` 配置了不同训练权重与 4096 的长窗阶段。MID 是可选继续训练，不是从零训练的前置条件。
- `scripts/cpt_train.py:1–5` → `scripts/stage_train.py:86–186,298–307` → `CorpusWindows.encode` → `nanochat/training_routes/encoding.py:26–58`。首段从 BOS 开始，后段用上一个 token 作前缀。重叠标签置 -100，原生 CE 之前变为 -1。 `--fim-rate` 改变样本顺序。`--replay-fraction` 默认 0.2，仅在有回放且无采样表时生效，显式 schedule 优先。
- `stage_train.py:393–395,690–702` 对 CPT、蒸馏按每例有效目标数加权，整窗分母跨 rank 求和。DPO 每对权重为 1。 `encoding.py:45–46,88–92` 拒绝空监督。第 720–741 行同步、裁剪和更新，默认 `training_routes/stage_optimizer.py:44–47` 的 AdamW。第 480–504、570–610 行检查训练契约，恢复/保存优化器、采样器、Torch RNG、可选 fair、KL、回放或域统计。第 625–641 行按外层步数重建 5% 暖启动和衰减。
- `stage_train.py:625–636,755–783` 处理信号、预算、定时与最终保存。普通采样按本地随机状态恢复，有序预取只提交已消费的状态。 `--retention-every` 触发周期保留能力验证，失败时阻止新快照发布。不是泛化的验证耐心早停。L2 证明周期验证会改变下一步行为。

## 阶段 07 · 指令微调

**状态为独立入口实测，版本 2 恢复失败。** `scripts/chat_sft.py:195–250` 先检查离线依赖，再选择初始来源或本阶段 checkpoint。初始来源允许 BASE、CPT、distill、DPO。第 399–438 行解析上下文、微批和全局批量，第 478–554 行设混合优化器与峰值。新训练沿 BASE 可选热启动，版本 2 主动设 `--load-optimizer 0`。真正的 SFT 恢复在第 1049–1072 行装载本阶段优化器。

- **数据与协议。** 第 557–624 行可选推理语料、可验证任务、LCCC 或内置 SmolTalk/MMLU/GSM8K 混合。内置从训练拆开发集，MMLU 用 auxiliary_train/validation。 `nanochat/chat_protocol.py:159–264` 合并开头 system 到首个 user，要求轮次符合协议。BOS、用户文本、assistant_start 和工具返回无监督。助手文本、结构化区域、工具调用与 assistant_end 受监督。 `nanochat/reasoning/protocol.py:9–29,37–50` 区分 chat、direct、steps。
- **打包与梯度。** `scripts/chat_sft.py:861–917` 只保留能完整容纳的助手回复。 `scripts/chat_sft_core.py:376–434,437–658` 实现 ConversationPacker 与消费快照。真正的训练预取使用 `nanochat/prefetch_worker.py:27–37` 对齐目标和掩码，验证转换可见 `scripts/chat_sft.py:920–938`。默认 `--isolate-conversations=0`，仅屏蔽非助手损失，打包的后一会话仍可看见前一会话。独立会话实验需显式开启隔离，位置重置另开。
- **归一化与停止。** `scripts/chat_sft.py:1970–2022` 先核对 packer 与真实标签并全局归约，空窗口跳过，固定步模式有最大空窗口数。第 2024–2077 行按全局有效 token 或加权区域归一，短尾不重复除以累积次数。第 2092–2122 行处理 FP16 溢出和优化器更新。按步数或一轮有效样本预算，另有耐心早停。第 1751–1813 行防止同一步重复计数。 `eval/loss_eval.py:176–339` 提供 BPB、target CE、可选答案 NLL 和区域指标。
- **恢复与测试。** 第 1418–1592、1625–1688 行保存计数、packer、RNG、scaler、早停与最终评测状态。 `scripts/chat_sft_core.py:25–90,325–365,658–699` 处理 RNG、契约和打包快照。重点回归 `test_chat_sft_core.py`、`test_sft_early_stopping.py`、`test_regional_sft.py`。总报告中直接 SFT 的重复恢复结果与 L1 的调度器错误可同时成立。
- **进入单任务 RL 的前置条件。** 本地对话源需在 SFT 时使用 `--verify-rl-holdout`。第 732–753 行计算与 GSM8K 留出集的重叠证明。 `scripts/chat_rl_state.py:20–68,90–105` 校验 SFT 来源、分区和中间蒸馏/DPO 的数据链。此约束针对单任务入口，不能套给所有 RLVR 任务。

## 阶段 08 · 偏好数据与奖励模型

**已接入，偏好数据校验有缺口。**

| 路径 | 实际监督与准入 | 输出与限制 |
|---|---|---|
| 离线偏好 | `nanochat/training_routes/encoding.py:60–93` 接收文本或以 user 结尾的多轮 prompt，要求 chosen/rejected 非空、不同，编码后仍不同。只监督最后回复及结束符。 | `scripts/stage_train.py:270–275,334–377` 校验不同文件哈希，可选 SplitGuard。 `admission.py:40–96` 规范化用户问题、组/父样本 ID。独立 DPO 默认未打开该检查，见 L5。 |
| 奖励头 | `scripts/reward_train.py:17–78,81–112,123–148` 冻结来源 GPT，对回复隐藏态做均值池化。pair 用两者差向量与无偏置线性头，outcome 用二元结果，process 用逐步累计前缀，quality 用文档标签。AdamW 和 BCE 更新线性头。 | 以验证损失选权重，输出验证准确率、源 ID、输入指纹、提示词哈希等。没有证据把该头解释为通用人类价值模型。quality 有独立训练入口，未见 BASE 默认调用它筛选全部数据。 |
| 在线偏好 | `scripts/stage_train.py:289–296,310–316,335–338,538–539` 按来源 ID 载入匹配的 pair/outcome 头。`scripts/online_pair.py:8–36` 最多四次采样，要求两条完整不同、得分不等的候选。 | 得分高低形成偏好对，进入 DPO。在线排序要求单设备，排除 hard 采样。 `tests/test_online_reward.py:50–70` 覆盖接入。 |

## 阶段 09 · DPO 与 RL

### 偏好目标

`scripts/chat_dpo.py:1–5` → `stage_train.main("dpo")` → `scripts/stage_train.py:244–259,383–399` → `nanochat/training_routes/objectives.py:8–26`。DPO、IPO 读原始源为冻结参考并校验分词器，SimPO 无须参考。下列目标是替代路线。奖励头只在在线构造偏好对时才是 DPO 的依赖。

- `nanochat/stage_objectives.py:7–19` 以回复 token 的 logp 总和形成偏好差。设 Δ 为 chosen 减 rejected，默认 β=0.1，DPO 损失为 `−log σ(β(Δpolicy−Δreference))`。初始两个模型相同时，理论值约 0.693147，本文微型 DPO 验证值为 0.6931471825。
- `nanochat/training_routes/preference.py:5–16` 的 IPO 和 SimPO 先按长度平均。IPO 把相对参考的差值拟合至 `0.5/β`，SimPO 用策略平均差乘 β 再减 margin。 `eval/stage_metrics.py:33–50` 以 margin 符号评估，平手记半分。DPO 的该值是相对参考的偏好准确率，不能解释为独立人工胜率。
- 未见原生 KTO、ORPO 或完整 critic/GAE 的 PPO 训练链。数据已有成对比较时优先保障 DPO 实验。若只有不成对标签再评估其他目标。

### 两条实际强化学习路径

| 维度 | `scripts/chat_rl.py` 单任务 | `scripts/rlvr_train.py` 与 `chat_rl --multi-task` |
|---|---|---|
| 入口与采样 | 第 404–469 行 `get_batch` 逐题用 Engine 生成，按尝试步、题目和采样批推导 seed，`tensorize_rollouts` 排除强制注入 token。默认 tools=off、temperature=1、top_k=0。 | `chat_rl.py:30–35` 或 `rlvr_train.py:50–52` → `stage_train.main("rlvr")`。 `nanochat/rollout/__init__.py:13–35,63–140` 校验任务，按组生成、预算截断并处理多轮环境。模型通过 `GPT.generate` 采样。 |
| 奖励 | `score_group` 使用 GSM8K 任务。 `nanochat/training_routes/advantages.py:1–9` 支持中心化、组标准化和 RLOO。 | `nanochat/rewards/__init__.py:220–259` 注册验证器。可选 outcome/process 头，`rlvr_train.py:11–23` 取逐前缀最低分。普通路径软奖励加成系数 0.25，未通过规则验证时封顶 0.999。 |
| 参数更新 | 第 838–869、878–965 行仅在有变化的组反传，按全局采样目标归一。零监督或无奖励差的尝试不推进成功更新，达到无信号上限时保存并报错。 | `stage_train.py:654–702` 基础路径用 `backward_group` 的序列 logp 与优势，按总采样组数及组大小缩放。全局无变化直接拒绝。高级路径 `policy.py:105–257` 用有效组或 token 分母，支持重采样、任务归一、DAPO 选项、非对称裁剪、可选自适应 KL。 |
| 计数与恢复 | 第 620–666、731–790、921–1025 行分别记录 attempt_step、successful_update_step、游标、无信号窗口，学习率按成功更新推进。耗尽尝试仍零次更新会失败。 | `policy.py:190–202,210–257` 多 epoch 缓存旧 logp，前 E−1 次在函数内更新，最后一次由 `stage_train.py:720–741` 处理。每个外层 step 可有 E 次参数更新。调度和保存仍基于外层步。 |
| 验证边界 | `tests/test_chat_rl_entry_smoke.py:94–211` 有替代源模型和受控轨迹，核对零信号和续训，不能证明真实自由生成能稳定获得正奖励。 | `tests/test_reward_system.py:61` 起有 DAPO 更新试验。 `eval/stage_metrics.py:19–50` 汇总 verified_accuracy、验证器和域指标。并行采样、专家并行、队列滞后及长期稳定性未在本文独立证明。 |

默认 `--advantage=grpo` 指组内标准化；默认 `policy_epochs=1`、`kl_coef=0`。只有 `stage_train.py:281–282` 的高级路径条件成立才调用 `policy_update`。单轮的旧值直接取当前 logp 的 detach，首轮比例为 1。不能把默认运行描述为启用了多轮裁剪和参考模型 KL。已有偏好/规则/学习型奖励元件可组合，但未见完整的人类或 AI 标注、校准、审计与再训练闭环，RLHF/RLAIF 只能列部分。

## 阶段 10 · 对齐与安全，部分

- 指令遵循有多轮 SFT、固定问答、直接回答和可验证推理，`eval/fixed_scoring.py:137–143,585–592` 接受 answer、clarify、refuse 并统计拒答前缀。前缀命中只能作为诊断，无法证明回答符合语义政策。
- `eval/strict_run.py:18–26,102–114` 区分本地和外部评测。fact_qa、unanswerable 提供事实性和不可答问题的局部信号。IFEval 等需要独立的逐例判定证据。 `eval/reasoning_eval.py:59–95,161–200,213–244` 分开过程可验证性、依赖、首错步骤、答案、截断与工具状态。
- 未见默认贯穿训练和发布的安全微调配方、独立政策合规裁决、通用事实归因评测、越狱及变体鲁棒性套件。建议按行为类型、语言和风险等级建设隔离集，分别统计误拒、漏拒、虚构和多轮一致性。规则验证器、工具沙箱与模型安全能力需要分别验收。

## 阶段 11 · 压缩、蒸馏与转换，部分

| 能力 | 入口与实际实现 | 限制 |
|---|---|---|
| 序列蒸馏 | `scripts/kd_generate.py:42–78,81–146` 支持本地或 Qwen 教师，生成回答并保留教师身份。 `scripts/distill_train.py` → `stage_train.py:303–317,383–385` → `training_routes/objectives.py:28–38`，无教师模型参数时做硬标签回复 CE。 | `admission.py:12–23` 的 prompt + response 格式要求 teacher，messages 格式可无教师。不能由 distill 阶段名推断实际做了 logits KD。 |
| 软标签蒸馏 | 指定 `--teacher-dir` 和 `--teacher-step`，第 244–265 行冻结教师并校验词表、指纹和共同上下文。 `nanochat/stage_objectives.py:22–38` 做 CE 与温度平方缩放的前向 KL，`training_routes/distillation.py:5–25` 支持 reverse、topk。 | 可选额外教师和学生在线样本。 `stage_options.py:67–79` 限制在线为单设备、必须有教师、纯软目标。候选采样见 `stage_train.py:540–550`。验证见 `tests/test_stage_training.py:23–59`。 |
| 原生权重压缩 | `scripts/stage_train.py:210–216` 开启 `--mx-qat`。 `nanochat/mx_quant.py:48–115` 有 FP4 打包、解包和假量化，`nanochat/inference.py:57–90` 提供 `--packed-mx`。 | 限于兼容 FFN 和训练过 MX-QAT 的模型。解包后计算，不能据权重体积推断加速。BASE 的 `--fp8` 为单独计算路径，详见优化审计。 |
| 旁路模型适配 | `scripts/qwen_train.py:37–38,83–124` 包含 NF4/FP4 适配器。`nanochat/qwen_inference.py:13–42,103–138` 有 INT8、FP8、NF4、FP4，`scripts/qwen_gguf.py:9–29` 调外部转换量化程序。 | 仅能证明旁路有实现。未见原生模型完整通用 INT8/INT4、GPTQ、AWQ、SmoothQuant、结构化权重剪枝、模型合并或通用 HF/GGUF 权重导出链。 `scripts/export_model_config.py` 导出配置不等于导出权重。 |

## 阶段 12 · 长上下文，接入，能力上限未验证

1. **原生训练。** `nanochat/model_config.py:18,49–50` 固定 RoPE base 为 100,000，默认 native，factor=1。 `nanochat/gpt.py:367–389` 计算频率，`attention_common.py:100–108` 支持只旋转子维度，QSA 的 `nanochat/attention/qsa.py:19` 会设置该维度。原生长窗需在训练时实际提供相应长度与有效监督，十倍旋转表缓存不能作为模型上下文承诺。
2. **已有短窗的扩展。** `scripts/stage_train.py:217–233,261–265,378–379,597–603` 接入 `nanochat/training_routes/context_extension.py:55–81`，要求增加长度，更新窗口、旋转表和运行策略，检查训练、验证都含目标长样本且最终确实训练过满长序列。auto 在原生源上选 linear，再扩展会保留已有缩放族。 `training_routes/rotary.py:2–7` 实现线性和 NTK 频率缩放。原生主线未见 YaRN、ALiBi、NoPE 可切换实现。
3. **评测与推理。** `eval/context_curriculum.py:101–158,192–210` 保留输出预算，按长度和位置测检索与理解并检查回退。 `eval/context_probes.py:89–154,189–212` 使用实际输入长度，`eval/context_validation.py:11–70` 绑定模型、tokenizer、后端与证据。 `nanochat/inference.py:44–52` 装载验证报告并可进一步降低运行长度。KV 与分块预填充用于推理。未实测 128K 或百万 token 的训练收敛及完整长窗生成。

## 阶段 13 · 评测与回归，基线隔离失效

| 目标 | 执行与意义 |
|---|---|
| 语言模型损失 | `eval/loss_eval.py:45–62,130–172` 对有字节且受监督的目标，按 FP64 汇总 nats，BPB = nats / (ln 2 × UTF-8 字节数)。 `eval/capabilities.py:110–141` 在固定语料上同时给出 validation_loss = nats / token 数和 BPB。可用 `exp(validation_loss)` 推得相同口径的 PPL。原生主线未见统一显式 PPL 输出。 |
| 训练/验证差距 | `eval/base_eval.py:103–201,337–483` 可分别跑 train、val 及指定 split 的 BPB 和 CORE。要以同一 checkpoint、长度、分词器、掩码和样本协议对比。不能直接拿训练 nats/token 减验证 BPB。 |
| 生成与知识 | `eval/chat_eval.py:121–164,235–242,343–365` 区分生成与分类，含 GSM8K、MMLU、ARC 等。 `eval/fixed_eval.py:62–104` 固定多轮问题与比较阈值，`eval/chinese.py:5–15` 另有中文任务。 `eval/reasoning_eval.py:95–147` 的多轮测试支持用模型自己的历史，不能把参考答案混入模型历史后报告为自由生成。 |
| 严格矩阵 | `eval/strict.py:13–27` 要求 22 项，`strict_run.py:18–26,56–76,126–206` 固定清单、样本和本地/外部来源。支持开发集筛选、冻结一份候选后独立终测。外部逐例裁决文件是输入依赖。L4 显示内容隔离未强制执行。 |
| 实验可比性 | `eval/promotion.py:26–79` 有阈值及成对回归，`eval/near_overlap.py:31` 提供近重复辅助扫描，`tests/test_paired_compare.py`、`test_strict_run.py`、`test_near_overlap.py` 可定位回归。辅助扫描不会自动填补 L4。 |

## 阶段 14 · 推理、服务与训练兼容性，部分实测

- `scripts/chat_cli.py:204–248,280–332` → `nanochat/inference.py:31–52` → `checkpoint_manager.load_model` → `Engine.generate_steps`。模板调用 `chat_protocol.render_next_turn` 保留历史 token，先检查上下文预算。 `nanochat/context_policy.py:45–130` 检查输入、剩余输出和验证记录。
- `nanochat/engine.py:26–146,279–350,361–403,479–590` 有 KV、前缀快照、批量、分块 prefill、按步骤输出、BOS/assistant_end/长度终止。 `GPT.generate` 第 821–856 行会重算前缀，使用相同采样函数，终止逻辑由调用者负责。主报告的 CPU 贪心实测包含分块 1、3、直接生成及 ContinuousBatch。
- `engine.py:167–192` 以 FP32 减最大值后 softmax，温度 0 取贪心。随机 top-k 按第 K 值为阈值保留所有并列，候选可超过 K，与历史风险清单的严格 K 口径有差异。 `tests/test_engine.py:707–718,763–774` 明确测试该行为。应先确定兼容契约。 `generation_config.py:11–14,74–83` 未接原生 top-p 或重复惩罚。Qwen 的 `top_p=1` 没有提供可调核采样。
- `scripts/chat_serve.py:77–133,138–165` 是本机 HTTP POST /generate 和 NDJSON 流。 `nanochat/continuous_batch.py:36–77,81–141` 支持入队、取消、按位置组批、合并与回写缓存，按贪心采样，不等同支持全部 Engine 生成参数、分页式 KV 或工具。请求在第 88 行用普通 JSON 解析，未见与严格数据读取一致的重复键拒绝。
- **模型独立能力。** `generation_config.py:59–62,81–83` 的 CLI 默认开启工具，固定评测默认关闭。 `scripts/chat_cli.py:23–45,297–325,351` 的算术验证能筛选和重试，空答还有工具展示分支。模型独立评测应关工具且不启用 `--verify-arithmetic`，记录实际生成选项和强制 token 数。
- **模型来源。** `scripts/training_cycle.py:302–304` 采用 `rlvr_checkpoints` 作为 RLVR 的输出目录，但 `nanochat/checkpoint_manager.py:39–42,1374–1378` 只登记 `rl` 对应 `chatrl_checkpoints`，见 L6。路径式评测 `eval/promotion.py:42–53` 可成功读取，不能据此推断 CLI 也支持这个 family。

## 基线复现、影响和验收

### 本次独立执行环境

WSL Linux，仓库根目录，`~/.venvs/nanochat-fa2-cu128/bin/python -B -`，`PYTHONPATH=.:tests`，`CUDA_VISIBLE_DEVICES=""`，`OMP_NUM_THREADS=1`，`MKL_NUM_THREADS=1`，`PYTHONDONTWRITEBYTECODE=1`，实测 Torch 2.9.1+cu128，CPU FP32/SDPA。使用 TemporaryDirectory 和 `tests/test_checkpoint_manager.py` 的 `make_tokenizer`、`small_config`，手动种子 123 初始化，再由各训练入口设本身默认种子。除特别说明，均用一层、宽 32、1 个 Q/KV 头、T=32、V=267。使用 `GPT.init_weights`、`bind_model_config`、`save_checkpoint` 发布真实临时模型。以下编号仅在本文内使用。

### L1 · P0 · 版本 2 无法从中间 SFT 步重启

**实测。** 在临时输出目录 `stage1` 写入可供 `find_last_step(..., purpose="model")` 选择的 step 1 模型。调用 `scripts.training_cycle.train_direct({"mode":"sft","steps":3,"args":["--device-type=cpu"]}, output, {"family":"base","step":7})`。在 `execute` 处只记录参数并用同一解释器运行原命令。

```bash
python -m scripts.chat_sft --device-type=cpu --num-iterations 3 --model-tag stage1 \
  --resume-step 1 --init-source base --model-step 7 --load-optimizer 0
```

退出码 2，报告 `--resume-step requires a nonnegative step and no --model-step`。 `scripts/training_cycle.py:103–112` 把新建与恢复参数一起传给 `scripts/chat_sft.py:135–136`。验证在加载前失败，因此此探针只需要可选中的模型，不声称该临时模型已完成 SFT。 `tests/test_training_cycle.py:31–72` 未覆盖中断后 SFT 分支。

**验收。** 新建时才传父模型步数，恢复时检查可续训状态、父模型身份和最终验证是否待完成。用同一版本 2 计划跑连续三步及在步 1、2 中断恢复，比较最近成功步、各组 LR、参数、优化器、RNG、已消费样本和最终报告。若提前停止，按真实已验收步数决策，不能直接把计划步数当成已有文件。

### L2 · P0 · 周期验证改变后续训练模式

**实测。** `eval/stage_metrics.py:15–51 evaluate_stage` 进入 eval 后直接返回。 `scripts/stage_train.py:621` 只在循环前恢复 train，第 765–778 行触发中途验证后下一步仍按 eval 执行。 `nanochat/attention_common.py:35` 据此关闭 attention dropout，`nanochat/gpt.py:128,741,810` 和 `gpu_profiles/stage_graph.py:24` 也按模式切换路径。eval 模式仍能产生梯度，损失有限无法发现问题。

| 条件 | 连续三步的有梯度前向模式 | 步 1 保存中止后恢复，合计三步 | 连续 / 恢复的最终验证损失 | 不相等的状态张量与最大绝对差 |
|---|---|---|---|---|
| dropout=0.5 | train、eval、eval | train、train、eval | 5.588312149047852 / 5.588311672210693 | 12，0.001024449011310935 |
| dropout=0 对照 | train、eval、eval | train、train、eval | 5.588306903839111 / 5.588306903839111 | 0，0 |

以下为本次探针的可重放代码。在上述 WSL 环境以标准输入运行，修改 `attention_dropout` 为 0 即为对照。模拟的是停止请求，其余前向、反传、优化、验证、发布和加载均由真实 CPT 入口完成。中止时退出码为 130。参数是为触发差异选定的测试值。

```python
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from test_checkpoint_manager import make_tokenizer, small_config
from nanochat.gpt import GPT
from nanochat.checkpoint_manager import build_model, save_checkpoint
from nanochat.model_config import bind_model_config
from scripts import stage_train


class PendingStop:
    def __init__(self):
        self.polls = iter([False, True])

    @property
    def requested(self):
        return next(self.polls)

    def install(self):
        pass

    def restore(self):
        pass


def observe(module, inputs):
    if isinstance(module, GPT) and torch.is_grad_enabled():
        trace.append((module.training, module.transformer.h[0].attn.training))


torch.manual_seed(123)
tok = make_tokenizer()
cfg = small_config(tok)
cfg.sequence_len = 32
cfg.compute_dtype = "float32"
cfg.attention_dropout = 0.5
model = GPT(cfg)
model.init_weights()

with TemporaryDirectory() as td:
    root = Path(td)
    src = root / "source"
    save_checkpoint(src, 0, model.state_dict(), None, bind_model_config(cfg), tokenizer=tok)
    train, val = root / "train.jsonl", root / "val.jsonl"
    train.write_text('{"text":"abcdef0123456"}\n{"text":"defgh1237890"}\n')
    val.write_text('{"text":"ijklnmop"}\n')
    args = [
        "cpt", "--source-dir", str(src), "--source-step=0",
        "--train", str(train), "--validation", str(val), "--steps=3",
        "--device=cpu", "--retention-every=1", "--max-loss-drift=10",
        "--save-every=1", "--lr=.001",
    ]
    trace = []
    with torch.nn.modules.module.register_module_forward_pre_hook(observe):
        sys.argv = args + ["--output-dir", str(root / "full")]
        stage_train.main("cpt")
        print("full trace", trace)
        trace.clear()

        sys.argv = args + ["--output-dir", str(root / "part")]
        with patch.object(stage_train, "StopSignals", PendingStop):
            try:
                stage_train.main("cpt")
            except SystemExit as exc:
                assert exc.code == 130
        sys.argv = args + ["--output-dir", str(root / "part"), "--resume-step=1"]
        stage_train.main("cpt")
        print("resumed trace", trace)

    def weights(name):
        return build_model(root / name, 3, torch.device("cpu"), "eval")[0].state_dict()

    a, b = weights("full"), weights("part")
    print("n_changed", sum(not torch.equal(a[k], b[k]) for k in a))
    print("max_diff", max((a[k] - b[k]).abs().max().item() for k in a))
```

**影响与验收。** 默认 `retention_every=0` 不触发中途验证。 `runs/formal_cycle.json:129` 的 joint 配置值为 10。CPT、KD、DPO、RLVR 共用该循环，本文只在 CPT 量化差异。应复用 `nanochat/training_routes/continual.py:61–68 evaluating` 或参考 `eval/stage_metrics.py:58–82` 的 try/finally。测试成功返回、异常返回、连续两次恢复和带 dropout 的每次训练前向。无 dropout 也要验证 mode 本身。

### L3 · P0 · 长窗示例到 SFT 的批量约束不成立

**实测。** `runs/training_cycle.example.json:102–126` 先扩到 131072，随后 SFT 未设批量。 `stage_train.py:570–579` 的 CPT 快照不带 BASE 的 user_config。 `chat_sft.py:304–307,399–415` 从模型继承 T，但退回 B=32 与总量 524288，并把回退值也打印为 Inherited。单 rank 的微批为 32 × 131072 = 4194304，大于总量。`nanochat/training_config.py:79–90` 拒绝不整除组合。

复现时只改微型模型为宽 24、3 个 Q/KV 头、T=131072，保存到临时 `$NANOCHAT_BASE_DIR/cpt_checkpoints/stage6` 的 step 100，使用 `bind_model_config` 和 tokenizer，不填 user_config。取该 JSON 的原 SFT 段，追加 `--device-type=cpu`，传 `train_direct` 和 `{"family":"cpt","step":100}`。子进程读出上述三个值并退出 2，未执行长序列训练。第一次试用宽度 8 被模型的 Smear 最低宽度校验正确拒绝，改用合法宽度后才测试本问题。

**验收。** 计划编译时计算 T、B、world_size、total 的所有组合并验证可整除。若该示例仍用单 rank、完整 131072 和总量 524288，可选 B=1/2/4，累积分别 4/2/1。若明确选择短窗 SFT，应独立验证长窗能力保持。另测日志正确标注显式值、继承值和回退值。

### L4 · P0 · 严格评测允许训练、开发、终测样本重合

**实测。** `eval/strict.py:100–111` 只读库存格式与摘要，`inspect_report` 第 114–137 行只查单项内部重复、数量及协议。 `select` 第 153–185 行冻结决策，`final` 第 188–213 行复核 ID 和库存完整性。没有计算训练库存、`training_probes`、开发题目与终测题目的交集。 `eval/strict_run.py:147–158` 和 `eval/run_matrix.py:116–129` 也仅核验库存。测试 `tests/test_strict_evaluation.py:41–73` 本身把 dev 样本用作 final 并期望发布成功。

复现使用真实微型 checkpoint 的 ID，评测分数由测试辅助函数合成，以隔离检查报告接纳逻辑。以下代码接在 L2 的 `save_checkpoint(src, 0, ...)` 之后、同一临时目录作用域内，替换余下的训练部分。

```python
    from eval import strict
    from test_strict_evaluation import report, policy
    from nanochat.checkpoint_manager import _verify_candidate_checkpoint

    uid = _verify_candidate_checkpoint(src, 0, purpose="model")["checkpoint_id"]
    candidate = dict(checkpoint_id=uid, dir=str(src), step=0)
    data = report(uid, score=.95)
    key = data["results"]["math"]["sample_hashes"][0]
    inventory = root / "training.sha256"
    inventory.write_text(key + "\n")
    pool = dict(policy=policy(), candidates=[candidate], training_probes=[key])
    strict.publish(root / "training_candidates.json", pool)
    strict.publish(root / (uid + ".json"), data)
    selection = strict.select(root, root, inventory)
    held = dict(data, split="final", selection_id=selection["selection_id"])
    target = root / "held.json"
    strict.publish(target, held)
    final = strict.final(root, target)
    dev = strict.read(root / "development.json")[0]["results"]
    print("selected", selection["selected"] == candidate)
    print("published", (root / "final.json").exists())
    print("same_protocol_count", sum(
        row["protocol"] == dev[k]["protocol"] for k, row in final["results"].items()
    ))
```

训练库存及训练探针均命中 dev 数学首题。复制 dev 报告，仅替换 split 与 selection_id，仍成功选择并写出 final.json，22/22 项的协议摘要完全相同。**证实隔离门槛缺失，历史实际数据是否受污染未知。**

**验收。** 用相同规范化规则和可流式查询的索引比对训练/探针与开发、终测，以及开发与终测。选择前冻结并核验全量源清单和开发题标识。终测生成前与最终报告入库时均须拒绝交集。加入只重叠一题、全量重用、相同问题改空白、遗漏 BASE/SFT 源、合法共享语言语料的 BPB/CE 和完全分离的正例。

### L5 · P1 · 严格读取与后训练 JSONL 准入不一致

**实测。** 在微型模型上以 `scripts.stage_train.main("dpo")` 读取一行训练、一行验证，CPU、1 步、源 step 0、每次全新输出，默认 β=0.1。

- 训练行为 `{"prompt":"same","chosen":"wrong","chosen":"right","rejected":"no"}`，验证行为 `{"prompt":"other","chosen":"right","rejected":"no"}`。 `data.dataset_reader.iter_records(...,{"text_field":"chosen"})` 返回 Invalid JSONL line。 `nanochat/training_routes/pipeline_audit.py:64` 的形式审查和 `scripts/stage_train.py:48` 读取均用普通 `json.loads`，后值覆盖前值。调用 `audit_stage_splits` 再以 `--data-guard=reject` 训练，仍成功发布，验证偏好损失 0.6931471825 → 0.6930125356。
- 改训练行为 `{"prompt":"other","chosen":"no","rejected":"right"}`。独立入口默认 `stage_options.py:47` 关闭 guard，尽管与验证共享提示且偏好相反，仍发布。显式 reject 时正确拒绝。正式版本 1 会强制启用 guard，故这项共享提示风险限定在独立/诊断路径。

**验收。** 统一后训练和审计 JSON 解码器，复用 `data/data_auditor/data_reader/readers/jsonl_reader.py:10–27` 的重复键与非有限数字拒绝语义，核查嵌套键、非法标签、中文代理项和行号。策略层的 prompt 隔离与语法层的严格解析应分别测试。检查失败不得生成新的已提交步。

### L6 · P1 · 多任务 RLVR 产物缺少原生聊天来源映射

**实测。** 与 L3 同型模型，写到临时 `$NANOCHAT_BASE_DIR/rlvr_checkpoints/stage6` 的 step 100。 `build_model(path,100,torch.device("cpu"),"eval")` 成功。执行 `python -m scripts.chat_cli --source=rlvr --step=100 --model-tag=stage6 --device-type=cpu --prompt=hi` 退出 1。调用栈为 `chat_cli.py:227` → `nanochat/inference.py:37` → `checkpoint_manager.py:1375`，抛出 `KeyError: 'rlvr'`。这里只验证 family 路由，没有将临时权重当作完成 RLVR 训练的模型。

**验收。** 统一调度器、模型枚举、聊天、HTTP、评测和保留策略的来源表，或增加等价且校验 ID 的路径绑定入口。保留 `rl` 与 `rlvr` 的不同恢复格式。用两个同名 tag 和同一步数但不同 ID 的模型，验证选择正确且贪心结果对齐。

## 修复前记录

获准修复后，以本地文件作为基线。SHA-256 前 16 位分别为 `scripts/training_cycle.py 623C131DC4F5F3AC`、`eval/stage_metrics.py 11B95D23B42733CC`、`runs/training_cycle.example.json 5293F4AC161CB9DE`、`eval/strict.py 90A8159DF4A6C275`、`nanochat/training_routes/pipeline_audit.py 6515C560C86D49A1`、`nanochat/checkpoint_manager.py BE29C1D5184E2D9C`。L1–L6 的入口、调用链、复现、影响与验收见上。重点防范修改后恢复错父模型、异常时未还原模式、吞掉非法 JSON、评测误拒同一分区共享语料、混淆两种 RL 权重等回归。拟用 WSL CPU 小模型原路复测、正反例和现有回归交叉验证，保护原有产物和历史模型。

## 修复结果与剩余风险

| 问题 | 变更与实测 | 剩余边界 |
|---|---|---|
| L1 · V2 SFT 恢复 | `scripts/training_cycle.py:100–133` 仅在新建时传父来源与步数。恢复时只给当前 tag 和恢复步，不重复载入父权重。到达目标步但缺应有的终评报告时续跑终评，已有报告校验步数与 checkpoint ID。用真实 SFT 子进程在第 1、2、3 步保存完成后分别退出 75，再续跑。三次均从正确步数恢复，最后完成报告验证。 | 本次覆盖固定三步。提前停止、预算耗尽时的跨阶段晋级，父模型被外部替换时的完整血缘追溯仍须独立验证。 |
| L2 · 验证模式 | `eval/stage_metrics.py:13–52` 复用 `continual.evaluating`，在正常和异常退出时恢复调用前模式。重放上文 dropout=0.5 探针，两条路径 3 次有梯度的前向及注意力模块全为 train，终值均为 **5.58831262588501**，差异张量 **0**，最大绝对差 **0**。 | 测试覆盖训练态、评估态、异常路径及真实 CPT 断点。不同子模块刻意设置不同训练模式的混合策略和多卡 RLVR 未实测。 |
| L3 · 长窗交接 | `runs/training_cycle.example.json` 给 SFT 显式传 T=131072、B=1、总量 524288。沿原临时 CPT → 真实 SFT 子入口实测 `accumulation_plan(524288,1,131072,1)` 返回本地和全局各 131072、累积 4 次。单测覆盖 W=1、2、4。 | CPU 探针在批量核验后主动停止，未训练 131072 长度。显存、长程准确率、其他设备数的整除及吞吐不由此证明。 |
| L4 · 评测交集 | `eval/strict.py:100–139,181–246` 流式核验训练清单，对比开发、终测与训练探针，冻结前把开发和探针指纹并集写到 `selection_exclusions.json` 并将摘要绑定到选择文件。同步接入 `strict_run`、`run_matrix` 的推理前检查、`collect_dev`、选模和终测发布。原探针依次拒绝训练清单重合、探针重合和开发改名终测。完全分离的合成报告 22 项正常发布。 | 同一分区内部不同指标可共享语料。检测依赖完整清单和统一的 `prompt_key`，无法识别未登记数据及语义改写。旧版无排除清单摘要的冻结目录不能直接新发终测，见 [兼容说明](../../eval/STRICT.md)。 |
| L5 · JSONL | `nanochat/training_routes/admission.py:8–27` 的 `parse_training_row` 在审查、原生后训练、持续回放、独立 post_train/奖励读取及严格评测登记共用。拒绝顶层和嵌套重复键、NaN、Infinity、溢出浮点及非对象行。原 DPO 入口对重复 chosen 报 `train.jsonl:1: Duplicate JSON key` 且未提交新步。改成唯一字段后一步成功，验证损失 0.6931471825 → 0.6930125952。 | 独立 DPO 默认仍允许关闭语义分区检查。对共享提示的拒绝要启用 `--data-guard=reject`，正式流水线会启用检查。其他独立 JSONL 消费者不在此次统一范围内。 |
| L6 · RLVR 来源 | `nanochat/checkpoint_manager.py:39–44` 增加 `rlvr` → `rlvr_checkpoints`。`scripts/training_cycle.py:318` 直接按表取输出，不再把未知来源隐式写到 RLVR。CLI 帮助同步更新。原模型通过 CLI，增加 `--max-new-tokens=1 --temperature=0 --enable-tools=0`，退出 0。独立测试以相同 tag、相同步数、不同 ID 对比 rl/rlvr 的来源和嵌入权重。 | 微型随机模型仅验证加载与单步解码。未证明训练后对话能力或 HTTP 全链兼容性。 |

### 续训核对与回归范围

L1 使用 `tests/test_sft_trajectory.py` 的独立 Python 进程、保存后中断和递归相等检查。复现时以 L2 相同 tokenizer 与随机种子 123，改用 T=64、embedding_precision=C、dropout=0，源为 BASE step 7，tag 为 trajectory。临时 train、val 各 20 个含一问一答的 Parquet 样本，row group 4。调度器 `train_direct` 目标 3 步，CPU FP32、SDPA、B=1、总量 64，`--save-every=1 --eval-every=-1 --eval-tokens=64 --chatcore-every=-1 --sft-shuffle-seed=23`，验证最小计数均为 1。测试进程禁用编译和版本库元信息采集。保存钩子分别在 step 1、2 和终步 3 提交后退出。对照组正常完成。各步 **13 个权重状态、完整优化器状态、tokenizer 摘要、去掉训练时钟的 sft_resume 及每步更新事件均一致**。累计监督 token 数依次为 27、54、81。

定向回归使用 WSL、禁用 CUDA、单线程、`PYTHONPATH=.:tests`、`python -B -m pytest -q -p no:cacheprovider`。下列批次有重叠，不能相加。

- `test_strict_evaluation`、`test_run_matrix`、`test_strict_run`、`test_continual`、`test_cycle_gates`、`test_stage_training`、`test_post_train`，40 通过、4 个 CUDA 参数用例跳过。
- 新增 `tests/test_text_lifecycle.py` 与 `test_cycle_gates`、`test_strict_evaluation`，22 通过。原先把交集当作有效输入的两个评测测试保留重叠数据作为拒绝用例，另用分离样本继续验证原来的选优、冻结、零分终测、摘要检查和拒绝重发逻辑。
- 接入 `collect_dev` 后重跑 `test_text_lifecycle`、`test_strict_evaluation`、`test_run_matrix`、`test_strict_run`、`test_cycle_gates`，25 通过、0 跳过。复测版 SHA-256 前 16 位为 `scripts/training_cycle.py 7F7C1598CF07B9F3`、`eval/stage_metrics.py 6EDFFB16D94B651E`、`eval/strict.py D90C3199C3ACD6DB`。

**发布判断。** 六项已复现的具体故障均有针对性修复和复测。未在本节验证真实多 rank NCCL、长期 RL 奖励稳定性、全部正式配方、跨模型量化质量、长窗上限、安全红队及性能 A/B。验证期间未改历史 checkpoint，未测试大规模新增指纹比对和 JSON 解析的吞吐或内存开销。

## 增补 · 指定的 Qwen4-35B-A3B 教师

新入口已将离线教师作为默认阶段，位置为 SFT → 八技能冷启动 → Qwen4 序列蒸馏 → 联合 RLVR → Agent → 可选 DPO。生成与训练可分机进行。学生从自身上一个合格检查点出发，使用学生词表监督回复，不直接移植教师参数或 token ID。服务采集、模型核对、数据清单见 [scripts/qwen4_teacher.py](../../scripts/qwen4_teacher.py)，单卡实测见[总报告第 6.3 节](LLM_FULL_AUDIT.md)。训练阶段由 [scripts/training_cycle.py](../../scripts/training_cycle.py) 检查清单绑定。自带的 20 训、6 验样本供验证流程，正式扩大规模前要替换。没有将临时教师服务开放至局域网。 

## Phase 17 补充验证

原先的阶段审计结论保留。新增[离线文字评测和推理对照](../phase17.md)，用于开发集诊断，未改变正式训练与晋级选择。微型检查点出现 34/34 正常结束且 0/34 答案通过的现象。训练后仍需核查任务正确率、未判定样本和实际生成预算。默认关闭连续请求缓存池，生产性能和模型能力未验收。
