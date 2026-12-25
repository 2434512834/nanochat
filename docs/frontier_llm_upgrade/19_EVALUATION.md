# 合成事实与严格评测

## 修改前记录

基线为 main 的 `ce3656fa8eedbbd4c56006c91279eadbd35d64ea`。按 AGENTS 与回归规范检查过工作区，以下目标文件修改前干净。其他工作中的改动包括 DSA、优化器、损失评测、训练脚本、测试、既有审计和实验输出。保留这些文件，不以工作区混合状态重建历史模型。Linux 版本、完整状态快照、命令和实测输出由本轮统一记录。

* 数据链路从 `data.capability_tasks.main → write_dataset → generate_split → memory_group / grounding_group` 生成对话、逐题回放、训练提示哈希和清单。训练入口通过 `data.verifiable_tasks.load_split → capability_tasks.load_rows → generate_split` 重建校验。评测走 `eval.fixed_scoring.load_suite → summarize_results`，组内顺序、对照题及未知答案均须保留。
* 评测链路从 `eval.strict_run.main → run → dataset / write_suite → strict.check_split → strict.verify → external / fixed / language → strict.inspect_report → strict.select / strict.final`。原策略有 22 项，损失与 BPB 共用语料，11 项在本机生成，9 项仅读入逐题分数。开发集选择及封存集阶段控制、评分协议、最低题数和晋级标准均不改变。
* 基线问题是旧版代号已洗牌，但“更新”和“登记”仍可在开发集定位唯一目标。原对照题只更换目标值，候选集合不同。外部成绩缺少原始输出核对、协议来源和真实开销。新增风险为改变旧随机流、实体冲突、歧义映射、样本身份错配、原始回执混用、置信度虚高与封存数据泄漏。
* 九类风险中，第 3、4、6、7、9 类涉及训练样本权重、生成终止与计分、检查点绑定、数据泄漏与质量外推。默认关闭新样本，分离合成规则与模型结果，验证同一检查点及数据指纹，不输出封存逐题结果。第 1、2、5、8 类涉及流与生命周期、精度、KV/注意力及分布式优化器，本变更不改对应路径。指标聚合只在 CPU 执行，不能替代 CUDA 验收。
* 验收先复现基线规则，再检查默认字节、随机状态、结构留出、独立解题、对照集合和污染扫描。严格评测检查真实评分逻辑、逐题完整绑定、错误拒绝、旧回执兼容、开发与封存边界。禁止以自造样本成绩替代公开榜单，禁止在本进程运行不可信输出。

## P0 合成任务捷径

历史 U/V/Z 固定标签已经在本轮基线洗牌。此次发现另一条独立捷径。在开发集的 `memory_current` 和 `memory_other` 中分别复制首个以“更新”“登记”开头的句子中的代号，不用读主体即可全对。这会让只会套句式的系统通过测试。旧版保留复现用途，新版作为可选诊断，避免改变正式训练。

| 同一规则或扫描项 | 旧版 v2 | 加 `--diverse-facts` |
|---|---:|---:|
| 复制首个指定动词对应的代号 | 2,000/2,000 | 312/2,000 |
| 规则命中率 | 100% | 15.6% |
| 训练与开发重命名后共享的事实图类型数 | 29 | 0 |

此处只测规则。固定种子 42，每个划分 1,000 组，取同样两个角色、相同数量的问题计分。上下文变长且任务难度变化，不能据此判断模型增益或计算吞吐。新模式保留其他任务种子和样本，给三个随机主体各一次登记、一次更新，再随机排序三种查询。记录中的不同实体使用定宽随机字符串，代号按十位数字采样，一组内不重复。对照题交换目标与另一主体的值，缺失题只换掉目标主体，三题共享候选集合、问题和字符长度。训练直接查询，开发留出一跳映射，测试使用两跳映射。独立随机流、协议号与组 ID 均进入重建校验。移除选项即可生成原始 v2，不要混合两版记忆任务的分母。

审计脚本只读生成的训练和开发样本，逐条由文本反解答案。它统计第一项、末项、答案槽位、字典序、数字后缀、最小实体、固定标签、字符长度、特殊标记、动词模板、提示哈希、标识符交集和按首次出现顺序重命名后的绑定图。图包含角色、跳数、主体重复模式和目标位置。重命名图交集不覆盖近义改写，特殊标记检查也不能覆盖真实 Tokenizer 的分词偏差。剩余风险包括字符等宽但 token 数不同、合成数据格式过于规则、历史回答可用于排除已选值。真实模型须用闭环历史和独立开发集另测。

```bash
python -m data.capability_audit --count 1000 --seed 42
python -m data.capability_tasks --output-dir outputs/diverse-facts-v1 --diverse-facts
python -m pytest -q --tb=short data/tests/test_capability_tasks.py tests/test_diverse_facts.py
```

## 9 项逐题证据链路

在已固定数据、训练样本清单及候选模型的严格周期中使用以下命令。所有路径指向本地受控目录，外部模型输出始终作为文本处理。

```bash
python -m eval.strict_run check dev "$BENCH" "$CYCLE" --receipts
python -m eval.strict_run run dev "$BENCH" "$CYCLE" "$REPORTS" --receipts --device cuda
python -m eval.strict "$CYCLE" select "$REPORTS" "$CYCLE/training.sha256"
```

输入为 `$BENCH/<checkpoint_id>/<metric>.receipts.json`。示例构造见 `tests/test_strict_evidence.py::bundle`。同一批九项必须全部使用此格式，不允许同时提供旧版汇总文件。原模式继续使用 `<metric>.json`，旧清单、策略阈值和协议不变。

* 头部需要 `schema=strict-receipts-v1`、`split`、`checkpoint_id`、`metric`、`protocol`、`dataset_sha256`、`tokenizer_sha256`。封存阶段还须匹配已经冻结的 `selection_id`。模型与分词器通过检查点元数据核验，题目 ID 来自数据集的 `prompt_key(prompt).hex()`。
* 每个文件还需完整 `commit`、`grader_revision`、`hardware`、`elapsed_seconds`、`gpu_seconds` 及 `generation`。后者至少含 `seed, top_k, top_p, temperature, max_new_tokens`，实际使用的其他生成参数一并保留。硬件与耗时为执行器申报值，不能独立证明计费或来源。外部沙箱须填 `sandbox_id`，对沙箱隔离本身仍需生产环境审计。
* `items` 按 `sample_hash` 一一对应原题。每项有字符串 `response`。本机复评分支拒绝额外打分字段。外部判断还需要这段 UTF-8 文本的 `response_sha256` 和下表所列的严格布尔值。空回复保留，不能丢题。未签名的回执仍依赖对提供方的信任。

| 协议 | 实现范围 |
|---|---|
| LongBench | 从响应重算 `passage_count`、`passage_retrieval_en`、`passage_retrieval_zh`。数据行要有 `prompt, task, answers`。按数字命中占比取最佳参考，其他任务拒绝。参见 [任务指标](https://raw.githubusercontent.com/THUDM/LongBench/main/LongBench/metrics.py) 及 [官方聚合](https://raw.githubusercontent.com/THUDM/LongBench/main/LongBench/eval.py)。 |
| IFEval | 调用 [Google Research 严格判断](https://raw.githubusercontent.com/google-research/google-research/master/instruction_following_eval/evaluation_lib.py)。需要已授权、固定版本的本地依赖，数据必须包含 `key, prompt, instruction_id_list, kwargs`。逐约束全通过才算成功。 |
| HumanEval、MBPP、LiveCodeBench | 沙箱回执 `passed`，每题恰好一个结果。 |
| SWE-bench Verified、Terminal-Bench | 沙箱回执分别为 `resolved` 和 `success`。参见 [SWE-bench 评分](https://raw.githubusercontent.com/SWE-bench/SWE-bench/main/swebench/harness/grading.py)。 |
| BFCL、中文多轮 | 分别读 `correct`、`blind_episode_pass`。工具调用及盲评须来自独立执行器。 |

预检只验数据和回执，检查可选依赖，不运行模型或评分器。正式开发评测存逐题原文、逐题分、来源摘要、二项 Wilson 区间或连续值 Hoeffding 区间及本机耗时。95% 区间按独立样本给出，存在聚类时不能作强推断。损失和 BPB 不套用准确率区间。原有 `development.json` 的 delta 以此前获准的候选为参照，只有谱系验证后才能称为相对父模型的改善。

开发集晋级前重验归档及分数。候选之间、开发到封存阶段强制锁定评分器版本和生成参数，禁止回退旧模式或只递交汇总分绕过回执复核。封存阶段沿用周期锁、选定候选、清单摘要、排除样本和一次性发布约束，输出目录不保留封存题目及逐题响应。封存输入和回执由数据持有方隔离保管。不要把封存集用于调参、训练或奖励优化。训练验证集必须纳入训练排除清单，探针必须列入 `training_probes`，清单本身无法证明所有来源均已登记。

## 回归记录

Linux 单进程基线组合 80 通过、2 跳过。首批严格评测相关用例 20 通过，加固回执后下列组合 30 通过，用时 6.64 秒。组合间有重叠，不累加计数。本地 Git 中 `data/capability_tasks.py` 的索引和工作区均为 CRLF，保留既有格式，按 `git -c core.whitespace=cr-at-eol diff --check` 检查变更行。证据目录为 `outputs/frontier-1645/`。

```bash
python -m pytest -q --tb=short tests/test_strict_evidence.py tests/test_strict_run.py \
    tests/test_strict_evaluation.py tests/test_run_matrix.py tests/test_diverse_facts.py \
    data/tests/test_capability_tasks.py
```

## 未验证范围

九项没有获得授权的完整公开题库和沙箱执行记录。当前支持数据接入、两类本机复评和七类外部判断校验，不宣称官方认证、真实榜单成绩或完整自主评测。IFEval 单元测试仅用接口替身。其余增强项中，主体保持、事实一致性和反事实题有合成诊断。MRCR、FrontierMath、FrontierCode、OSWorld、Agent、真实长文、中文泛化、写作、工具安全与持续学习遗忘尚无本轮完整实测。不能拿合成诊断替代。未改模型前反向、梯度、优化器、分布式、检查点格式和正式超参数。没有训练速度或真实模型质量增益结论。
