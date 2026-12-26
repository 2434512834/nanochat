# 中文课程、数据隔离和三模型对测

## 改动前记录

本轮只开发。验收状态 **BLOCKED**，未执行训练、测试、验证或对测。

基线为本地 `main@3f2d0953706270667cc6b3a6ad47c6bb46988f07`，本地跟踪引用 `origin/main` 相同。与任务引用的 `cd653c84` 比较，已增加课程生成器、训练运维和质量审计等代码。原工作区的 `eval/loss_eval.py`、`nanochat/corpus/registry.py`、`scripts/agent_smoke.py`、`scripts/chat_sft.py`、`scripts/training_cli.py` 有修改。另有未跟踪的 specialists、训练运维模块、审阅和实验文件、备份及输出，均须保留。按消息中 01–03 的要求开发，未见单独任务附件。项目指定 WSL Linux，仓库声明 Python 3.10+、torch 2.9.1、tiktoken 0.11.0、pyarrow 21+。实际安装版本与硬件未探测。

|目标与已确认现状|实际调用链和计划改动|风险与待验|
|---|---|---|
|01 补齐中文能力入口。提交 `24a90db` 已包含三个模块，部分题目的条件、输出指令和留出标签需要对齐|scripts.zh_curriculum → data.zh_skills.publish → curriculum → zh_reason → 训练视图与中文评分。预计改 zh_reason、publish 并新增 test_zh_reason|新题与旧数据的 SHA、历史指标可比性。待验分区、语义复算、证据引用、确定性与已冻结版本读取|
|02 隔离会话和训练阶段。旧 NFC 正文摘要保留空白和宽度，不能覆盖历史报告的紧凑匹配。Parquet 视图和后训练的分区检查分开进行，部分会话字段未进入实际准入|data.cli / scripts.d32_lccc → data.parquet.convert_to_parquet → 数据视图。scripts.launch_text → scripts.training_cycle → training_routes.pipeline_audit / admission。scripts.training_quality → training_ops.quality、quality_index、quality_rules。共用 data.session_identity，新增 LCCC、质量和全链路测试|高风险为跨集误放行、过度折叠、截尾、代表选择、索引膨胀、旧摘要复用与续训漂移。待验跨格式、跨阶段、反序输入、重复、损坏、变更、重放与原子发布|
|03 统一三方判分。旧协议无法逐条核对外部模型的终止条件|experiments/text_lab/benchmark/bench.py 生成题集 → scripts.paired_eval 采集 → bench 校验与配对评分，新增业务题生成和 test_paired_benchmark|终止与长度边界、参考答案外泄、错配、漏答和版本混用。待验旧版兼容、新版异常分母、采集、冻结题集与真实三方结果|

计划在后续 WSL 验收中先执行定向及历史回归，再对全量数据重建新版本、逐阶段复扫并核对 SHA256。保持模型、优化器、分词器、训练默认值与已发布数据不变。同一冻结输入需对照连续训练和中断续训的损失、梯度、有效更新、优化器状态、数据游标及 RNG。后续再测真实 GPU、分布式一致性和同机同输入的耗时、内存及吞吐。历史报告中的比例仅是旧快照的风险线索。

## 本轮改动与使用范围

|任务|本轮涉及文件|行为|
|---|---|---|
|01 中文课程|data/zh_skills/{curriculum,publish,zh_reason}.py，tests/test_zh_reason.py|concept 的两跳关系和干扰项随分区变化。reasoning 的反事实天气由观察值反转。reliability 的纠错草稿和 JSON 答案要求分开。新清单写入 generator_revisions，保持 v1 格式和旧组 ID。|
|02 去重|data/session_identity.py，data/cli.py，data/parquet/convert_to_parquet.py，scripts/d32_lccc.py，tests/test_lccc_isolation.py|两个转换入口均可选 `--session-isolation`。按 val、test、train 保留代表。检测原 NFC 正文、紧凑全文、完整问答和源组冲突。保留样本原文及 SHA256，完整会话键忽略最后无回答的用户轮。|
|02 审计|nanochat/training_ops/{quality,quality_index,quality_rules}.py，tests/test_session_quality.py|audit_rows 和 audit_sources 共享规则。每个阶段和分区保留匹配见证。held_out_vs_train 以每份留出源的原始行数为分母，按行去重统计命中会话、紧凑正文、问答、提示或会话 ID 的行。stage_matches 统计身份命中次数，不能当作样本数。|
|02 启动与续训|nanochat/training_routes/{admission,continual,pipeline_audit,session_audit}.py，nanochat/training_ops/formal_recipe.py，scripts/{launch_text,sft_cycle,training_cycle,reward_train}.py，tasks/lccc.py，tests/test_session_pipeline.py|从 launch_text 的视图绑定、课程启动、修复回调进入 audit_stage_splits。先登记留出，再对 BASE、MID、SFT、蒸馏、偏好、奖励、RLVR、回放和修复源检查。检查本地 SFT 选中记录，Parquet 分批读取。奖励头同时记录原始提示摘要和紧凑摘要。严格模式拒绝缺少新清单的旧导入头。|
|02 封存评测|eval/{strict,strict_run,run_matrix,collect_dev}.py，tests/test_strict_session.py|strict_policy 的训练排除清单增加紧凑摘要。开发与终测分别复算 sample_hashes 和 compact_hashes，检查原题 SHA256、版本、选模及冻结排除集合。保留原始评测文件供本地复核。训练无需打开封存题集。|
|03 三模型|experiments/text_lab/benchmark/{bench.py,practical.py,README.md}，scripts/paired_eval.py，tests/test_paired_benchmark.py|v2 绑定题集、金标、终止和输出预算。仅自然结束的正确答案得分，截断、空答和异常留在分母。新增六类业务模拟题、多轮采集和本地私有题对导入。[对测输入、命令及评分口径](../../experiments/text_lab/benchmark/README.md)。|

工作区另有并行开发。上表只记录本轮涉及的文件，包含对并行工作区中未跟踪的 formal_recipe.py 的增量接入，不代表这些文件的所有改动均来自本轮。

### 开关和数据版本

- 会话隔离对 NFKC 文本执行 casefold，再移除所有空白。内容匹配键仅用于隔离。逐轮键保留顺序和边界。代码、大小写敏感符号和短提示可能误撞，须复核命中记录。训练内重复可在质量配置中显式加入 `"reject":["duplicate_session"]`。不同回答共享同一问句不在转换时直接合并，跨分区提示重合仍会阻断严格准入。
- 正式启动使用 `--session-isolation`，或在 training_ops 配置中指定 `"data_quality":{"session_isolation":true}`。训练计划固定规则版本，严格评测冻结排除摘要。单独开启转换或审计选项只影响该入口。旧运行沿用原计划、原数据和原清单，新版本使用新目录。不能把新数据接到旧训练游标继续训练。
- 质量报告只覆盖显式来源。保留既有近重复、语义、答案泄漏与其他质量规则。命中率不代表实际已消费比例。紧凑匹配不能证明无改写、任意文中片段或外部分词器训练污染。严格选模保留原门槛，人工导入评测仅使用可信本地原题和报告。

### 后续 WSL 验收命令（未执行）

在已安装项目依赖和 data 可选依赖的 WSL 环境运行。全量转换前分配足够的临时磁盘，使用新输出目录。

```bash
cd /mnt/d/nanochat
export NANOCHAT_OFFLINE=1
python -m pytest -q tests/test_zh_{reason,task_groups,publish,eval}.py
python -m pytest -q tests/test_{lccc_isolation,clean_dialogues,session_quality,training_quality_ops,session_pipeline}.py data/tests/test_{data_cli,data_converter,quality_provenance}.py
python -m pytest -q tests/test_{text_integrity,prepare_exact_view,launch_text,launch_3090,frontier_mid_sft,lifecycle_budget,lifecycle_regressions,online_reward,continual}.py
python -m pytest -q tests/test_{strict_session,strict_evaluation,strict_run,strict_evidence,run_matrix}.py
python -m pytest -q tests/test_{paired_benchmark,quality_routes,evidence_training}.py
python -B -m unittest discover -s experiments/text_lab/benchmark -v
OUT=$(mktemp -d)
python -m scripts.zh_curriculum data --config runs/zh_smoke.json --data "$OUT/zh"
python experiments/text_lab/benchmark/bench.py make --profile practical --seed 81345 --groups 100 --out "$OUT/work"
```

以下使用实际本地文件。LCCC 原始目录和固定归档按现有材料选用对应入口。质量配置需为每个来源填写 source_id、stage、split、path 和已核实的 sha256，并在 options 中开启 session_isolation。全量审计要分别提供训练、验证、测试和各阶段的实际输入。独立处理受控的封存集，避免把金标交给训练进程。

```bash
python -m data.cli convert --dataset-path "$LCCC_SOURCE_DIR" --output-dir "$NEW_ROOT" --preserve-turns --session-isolation
python -m data.cli verify --dataset-dir "$NEW_ROOT/lccc_base" --reject-cross-split
python -m scripts.d32_lccc "$ARCHIVE" "$NEW_ROOT/d32" --session-isolation
python -m scripts.training_quality --config "$QUALITY_CONFIG" --output "$OUT/quality"
# 按项目既有布局准备好新数据和正式配方后，单独检查实际绑定的 data/base 与 data/dialogue
python -m scripts.launch_text a800 --stage-data --session-isolation
```

需检查每个来源的读取、保留、拒绝计数守恒，确认实际绑定的全部分片和冻结配方与新清单一致。查看完整覆盖范围、受保护分区命中、近重复和人工复核结果。三方使用同一份公开题集和协议分别采集，按对测说明用 `score --require-strict` 评分。模拟业务题不能代替私有真实题。

## 历史回归风险和结论

|规范|相关性与待验方法|状态|
|---|---|---|
|4.1 CUDA 与跨流|未修改流、事件、异步传输，真实采集随入口复验|未验证|
|4.2 数值|未改算子与优化器。检查报告计数、正确率分母、异常值拒绝|未验证|
|4.3 训练正确性|抽样、监督与预算逻辑不变。新数据另核有效监督、参数更新与课程覆盖|未验证|
|4.4 生成边界|核对最后合法 token、超长多轮历史、非自然结束与空答|未验证|
|4.5 KV 与注意力|未改引擎、注意力后端或缓存所有权。需真实检查点采集|未验证|
|4.6 完整性与恢复|输入 SHA、冻结清单、旧模式、故障发布、篡改和精确续训|未验证|
|4.7 数据与分词器|留出优先、会话边界、跨阶段、分区、重扫及分词器来源|未验证|
|4.8 分布式|未改 collective 或分片。正式多卡预检一致性和恢复待验|未验证|
|4.9 性能|同一快照比较扫描耗时、SQLite 空间、内存、训练吞吐与峰值显存|未验证|

P0 发布风险仍包括实际数据污染及对测偏差。P1 风险包括过度匹配、额外磁盘与扫描开销，以及旧清单无法提供新增身份。没有重新计算历史 LCCC 比例，没有实测三方能力。外部模型终止原因和 token 用量依赖采集方保存的原始证据。

本轮仅阅读代码、文档和 Git 元数据并写入改动。测试执行 0 项，无通过、失败或跳过统计。WSL、GPU、CUDA 和实际 PyTorch 版本未采集。Loss、梯度、梯度范数、参数更新、优化器状态、RNG、恢复、性能与显存对照均未验证。最终状态 **BLOCKED**，待后续验收。
