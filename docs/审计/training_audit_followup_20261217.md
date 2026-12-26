# 训练链路整改复审

本报告对应 [原始 38 项审计](raw_to_model_audit_20261217.md)。原报告保留整改前状态。以下结论仅针对工作区代码和隔离测试数据，正式数据的质量与最终权重能力仍需另行验收。

## 操作入口与兼容性

### 正式训练和诊断训练

`runs/4060.sh` 默认 smoke 保留短流程。正式运行指定 `NANOCHAT_4060_PROFILE=formal`，显式给出 BASE_STEPS、SFT_STEPS、NANOCHAT_4060_QUALITY_POLICY、NANOCHAT_4060_SPLIT_AUDIT_REPORT 和 NANOCHAT_4060_EVAL_SUITE。使用 `runs/acceptance.sh --quality` 也会进入 formal，另需原有 NANOCHAT_ACCEPT 系列变量。不存在合适语料、阈值或封存评测集时，不应以测试夹具代替。源目录由 LCCC_SOURCE_DIR 指定，Parquet 根目录由 PARQUET_OUTPUT_DIR 指定。

- 仅有计划位置数不能证明样本已被学习。正式模式在 Base 前执行 scripts.pretraining_audit，核对文件摘要、原始行数、拒收、去重与入库量，按 train 和 val 的 domain 做确定性蓄水池抽样，默认每组至多 256 条。检查编码可逆，报告词表、样本中不同 Token 数、P95、超出上下文的文档数和字节压缩比。test 仅校验文件完整性与清单，不采样调参。
- 复用时对比 pretraining-audit.json。脚本不会自动推断合适训练步数或压缩率阈值。超长文档数不能直接当作截断损失量。
- 若指定的训练解释器缺少 ijson，4060 使用 uv 独立的数据转换环境。该环境需要本地缓存或可用的软件源。
- `scripts.campaign accept --require-quality` 要求 quality_passed 明确为 true。smoke 的 null 仍表示未评估。正式 4060 验收仍针对 Base/SFT，不会自动验收外部追加的 RL 检查点。

### 阶段训练

`scripts.stage_pipeline` 的版本 1 清单可增加顶层 `"profile": "formal"`。默认 diagnostic 仍允许无门槛的诊断执行。formal 每阶段须有主验证门槛，默认补入 `--data-guard=reject`，允许更换为 dedup，不能关闭。loss 支持上界或相对初始损失的最大增量（绝对差），偏好准确率使用下界。门槛纳入正式阶段身份。门槛未达标会停止下游晋级，但检查点仍保留用于排查。阶段门槛不等同于封存能力评测。

- 正式清单先登记所有阶段验证样本，再扫描所有训练来源，跨阶段比较整篇 CPT 文本、KD 各轮用户提示、DPO 最后一轮用户提示、group_id 和 parent_id/sample_id。文本采用 NFKC 与空白归一化。分组字段请使用跨数据源唯一的命名空间。精确比较无法识别语义改写或嵌入长正文的相似题目。该检查只覆盖清单列出的输入，源模型更早阶段的数据需单独审计。
- 单独调用 cpt_train、distill_train 或 chat_dpo 时传 `--data-guard reject` 或 `dedup` 才会启用组和提示检查。单阶段 CPT 可另用 `--reject-overlap-tokens`。同题不同答案可用于同一训练集内的偏好构建，不能同时充当未见题验证。
- distill_train 接受 messages，或 kd_generate 生成的 prompt、response、teacher 三字段。记录各输入 teacher_counts，优先检查文件摘要。离线教师 ID 是生成数据的声明，不能单凭该字段证明教师生成的答案正确。
- 在线蒸馏复用产物时核验主教师和附加教师的现存检查点，版本化权重比较 ID 并验证文件完整性，旧版权重比较 SHA256。缺失或变化会停止复用。
- `--example-storage disk` 将编码样本放入每进程的匿名临时文件，内存保留索引。可配合 uniform、length、hard 和 dedup，退出或出错时关闭文件，恢复时从输入重新生成。建议在 WSL 将 TMPDIR 指向容量充足的 Linux 文件系统。每个进程仍会单独编码，排序、指纹、提示集合和单文档仍占内存。
- 一旦指定 sampling_schedule，训练按 schedule 选择数据源。每个声明的来源至少在一个阶段有正权重，包括 replay。此时不能依赖 replay_fraction。

### SFT 接入强化学习

本地 SFT 如计划后续进入现有 GSM8K RL，使用 `--verify-rl-holdout`；4060 对应 `NANOCHAT_VERIFY_RL_HOLDOUT=1`。预先准备 GSM8K main/train 的本地缓存和清单。扫描当前本地 SFT 数据中实际可用的用户提示，与 RL 相同留出划分核对，记录各集合行数、SFT 数据指纹和 GSM8K 指纹。恢复时重做检查。未启用或原始证据缺失的旧检查点不会被自动认可。该功能未证明原始 Base 语料不存在 GSM8K 语义改写，也未替代其他 RL 任务的独立留出设计。

## 38 项逐项判定

“通过”仅指原问题限定的接口或约束已通过对应测试。“部分”列出余项。原审计中的可选能力按所选路线实施。

| ID | 状态 | 复审结论 |
|---|---|---|
| A01 | 部分 | 源目录缺失时提示具体覆盖参数，转换依赖有独立环境回退；真实语料路径未配置 |
| A02 | 部分 | 区分 smoke 与 formal，正式必须显式预算；仍需基于真实曝光与算力制定配方 |
| A03 | 通过 | 旧 KD 格式进入统一入口，记录教师并可重载；歧义格式拒绝 |
| A04 | 通过 | 新本地 SFT 可显式构建真实留出证据，未通过时拒绝；仅限 GSM8K |
| A05 | 部分 | 同题异答、规范化及父样本泄漏已拦截；不包含语义改写检测 |
| A06 | 通过 | 正式路径不再把未评估当作达标；诊断模式保持兼容 |
| A07 | 通过 | 正式模式要求有效门槛，复用时重验主教师及附加教师 |
| A08 | 部分 | 支持临时盘随机读取和续训等价；未实现跨进程共享缓存和分片游标 |
| B01 | 待补 | 实际来源授权、版本和用途准入登记 |
| B02 | 部分 | 转换总量、逐来源与物理样本数核验；仍需逐源角色和轮次抽检 |
| B03 | 待补 | 隐私、凭据、广告检测和误杀抽检 |
| B04 | 待补 | 分领域知识质量评分及采样验证 |
| B05 | 部分 | 阶段样本组与派生 ID 比较；真实来源需生成稳定分组 |
| B06 | 部分 | 正式阶段清单统一比对；未覆盖所有上游语料、外部题库及语义近似 |
| B07 | 部分 | 输出词表与抽样压缩报告；候选词表对照仍需正式数据 |
| B08 | 部分 | 新增分域可逆性与长度分布，未定义不同语种的合格阈值 |
| B09 | 待补 | 默认链路缓存启用收益与吞吐基准 |
| B10 | 部分 | 小型端到端测试核实数据入库和权重更新；仍需跨阶段逐 Token 可视化 |
| B11 | 待补 | 汇总 Base、SFT 与后训练唯一曝光与重复率 |
| B12 | 待补 | 多领域真实数据配方与有效 Token 配比 |
| B13 | 部分 | 加入正式预算预检与恢复测试；真实收敛曲线和多种子对照未做 |
| B14 | 部分 | 4060 可选留出核验；其他非默认模型参数尚未统一透传 |
| C01 | 部分 | 统一阶段清单增强，尚未把 Base、SFT 与 RL 纳入同一编排器 |
| C02 | 部分 | 任务配方检查遗漏来源；Parquet 到阶段数据通用导出未实现 |
| C03 | 待补 | 阶段中途评估、自动最佳点回退和遗忘阈值 |
| C04 | 待补 | 长度分桶和跨段推理质量验收 |
| C05 | 待补 | 独立 FIM 语法和执行准确率 |
| C06 | 部分 | 教师身份复核完成；离线稀疏概率缓存与跨词表适配待补 |
| C07 | 部分 | 增加离线 KD 适配，本地 SFT 多源联合采样未接入 |
| C08 | 待补 | 角色协议迁移与多工具训练 |
| C09 | 部分 | 偏好题目隔离与门槛方向检查；标注一致性和长度偏差待补 |
| C10 | 待补 | 多候选拒绝采样、答案验证、错误类型回流 |
| C11 | 部分 | 本地 SFT 接入现有 GSM8K；通用 RL 注册和奖励审计待补 |
| C12 | 部分 | 阶段门槛绑定且失败停止；待统一最佳模型及放行标签 |
| C13 | 待补 | 记录封存测试集访问次数，隔离开发过程中的测试观察 |
| C14 | 部分 | 4060 正式验收加强；末阶段独立能力矩阵与区间评估待补 |
| C15 | 部分 | 验证新进程交接和重载；精简独立模型包与归档流程待补 |
| C16 | 部分 | 原始 JSONL 到 Base/CPT、SFT 留出证明及恢复已分段验证；未跑完整正式语料到封存能力验收 |

## 复测方式

2026-12-17 在 WSL 运行下列选定测试，291 项通过，0 失败、0 跳过，耗时 159.76 秒。包含进程级 SFT 轨迹对照、Campaign 断点恢复与评估重试。数据工具额外依赖从本地 uv 缓存安装到隔离临时目录。两个 Bash 入口通过 bash -n。未进行正式全量训练、真实多 GPU 验收或封存能力评测。

在 WSL 进入项目根目录，使用已安装项目 GPU、数据、pytest 依赖的环境。旧 Excel 测试还需 xlwt。示例分行仅为可读性。

```bash
export NANOCHAT_RUN_SFT_TRAJECTORY=1 NANOCHAT_RUN_CAMPAIGN_SMOKE=1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
python -m pytest -q --tb=short \
  tests/test_audit_repairs.py tests/test_stage_training.py tests/test_rl_stage_source.py \
  tests/test_chat_rl_state.py tests/test_cpt_routes.py tests/test_training_routes.py \
  tests/test_parallel_stage_routes.py tests/test_campaign.py tests/test_acceptance_script.py \
  tests/test_sft_trajectory.py tests/test_chat_rl_entry_smoke.py tests/test_chat_sft_offline.py \
  tests/test_campaign_budget.py tests/test_campaign_process.py tests/test_post_train.py \
  tests/test_checkpoint_manager.py tests/test_model_config.py tests/test_chat_sft_core.py \
  tests/test_context_policy.py tests/test_raw_to_weights.py data/tests \
  -rs
```

- `tests/test_raw_to_weights.py` 生成 50 条 JSONL 记录，其中 1 条空、1 条重复。核对入库 48 条，真实训练小词表、Base 两次更新和 CPT 一次更新，检查最终权重变化与分词器一致。CPT 使用单独构造的领域样本，测试门槛故意宽松，仅验证流程。
- `tests/test_audit_repairs.py` 覆盖格式歧义、同题异答、跨阶段泄漏、父样本、教师变化、质量门槛、磁盘采样一致性、旧蒸馏来源复核和本地 SFT 进程。GSM8K 测试数据为本地合成的两个问题，不代表官方基准成绩。
- `tests/test_stage_training.py` 同时验证 memory 和 disk 两种后端中断恢复后权重逐项一致。
