# 26–37 中文专项训练和独立评测

## 开发记录

修改前基线为本地 main 的 be9264deabaccfeaafb5610293af0e566ef69fda。工作树已有未提交的课程、推理、评测和实验文件，开发过程中还出现了通用场景字段等并行改动。保留这些改动。依赖声明为 Python ≥3.10、Torch 2.9.1。未收到任务书正文外的附件或 17 条原始验收样例，回归用例由本轮另写。

工作期间观察到 main 经 199d4e2 前进到 5669ed5，部分文件已纳入提交。本轮没有执行 Git 提交或推送。原有 13 个专项能导出独立 JSONL，23 个模块用 Deck，通用分组课程只接受固定任务及一个可选进阶课程。原生评测器要求文本回答，无法直接读计算器分段示范。计划在发布、冻结、后训练、独评边界增加可选适配，隔离训练和封存分区。新数据能否改善模型尚无证据。

- P0 风险为跨集泄漏、错标监督和把开放回答当成可验证成功。隔离用户轮次和组，偏好反例留在私有记录和 DPO，开放题保留人工复核。
- P1 风险为混合奖励误走 exact、生成被截断、场景继承参数错位、配方或检查点漂移。沿用已有配置和字节绑定，新增混合验证器选择与直答预算边界。
- 后续验收计划包括正反例、重复键、分区和极端值、工具观察遮罩、监督权重与梯度、参数更新、保存与恢复、多 Rank 和性能。用户要求本轮只做开发与静态检查。

## 使用入口

下面是后续 WSL Linux 操作示例，本轮未运行。OUT 需指向新实验，TOKENIZER 指向已发布词表。先单独训练需求分析时，两个命令使用完全一致的选择。

~~~bash
cd /mnt/d/nanochat
CFG=runs/zh_tracks.json
python -m scripts.zh_curriculum data --config "$CFG" --data "$OUT/data" --select requirements=24
python -m scripts.zh_curriculum near --data "$OUT/data" --report "$OUT/near.json"
python -m scripts.zh_curriculum freeze --config "$CFG" --data "$OUT/data" --select requirements=24 \
  --tokenizer-dir "$TOKENIZER" --recipe "$OUT/epoch.json"
~~~

near 独立查找词面近重复，命中需先检查来源，不能据此证明语义隔离。冻结沿用 local-sft-v1。按[原生训练参数](zh_training.md)把 epoch.json 交给 scripts.chat_sft 的 --sft-sampling-recipe，或交给 scripts.launch_text 的 --sft-local-recipe。示例上下文为 4096，实际配置需匹配父模型和训练参数。

[统一配方](../../runs/zh_tracks.json)列出 23 个模块、13 个专项和 10 个应用方向。省略 --select 使用文件的完整采样计划。指定 --select 会把所选任务替换为单阶段精确组数计划，如 `--select D01=1 D23=1 specialist.logic=6 requirements=12 dialogue=6`。这是冻结数据顺序和配比，模型仍共享权重，没有按语义任务冻结模型层。需要多阶段或回放时在配方中设置 mixture.phases 和 max_exposures，不传 --select。分组权重不是 Token 占比，查看 phase_stats 的实际监督份额。超出可用组数时冻结拒绝执行。

- D01–D23 对应 [catalog.json](../../data/zh_skills/catalog.json)。每组为一个模块的一个原始场景。保留全部子技能标签，validation 映射为 dev。只有 train、dev、test，永不复制为 OOD。模块按原始完整题库发布，groups 不裁剪题库。
- specialist. 前缀区分 13 类专项与同名通用任务。可在 tracks 和 weights 同时添加原有通用任务名。每个生成任务按 data.groups 给出的分区组数生成。原 scripts.zh_specialists 发布的独立目录亦可供 zh_eval 和 zh_curriculum freeze 读取，后者配置的 data 应为原始发布配置，权重键用原始无前缀任务名。
- 对话、需求澄清、行业文稿和开放译文按可观察约束评分。reward 为 1 仍须人工判断语义。对话包含倾诉转建议、多轮反馈和话题恢复。需求修订按更新后的业务规则核对三个边界。写作覆盖产品、开发、测试、办公、电商、营销、教育、分析、文学、运维。翻译含双向资源字段和技术说明。
- knowledge、search、citation 使用合成知识库与离线 HTML。按决策、改写、召回、重排、第二跳、证据答复拆题。来源检查考虑生效时间、失效时间、可信标记、冲突和缺失。nanochat.agent.offline_search 可处理本地快照。阶段题不能证明端到端自主搜索能力，未接实时互联网。
- deep_reasoning、adaptive、analysis 分别提供采购方案与关键路径、直答和深算决策、统计报表。按输入重算中间值、依据和结论。封闭题要求明确格式，不能据此推断开放推理质量。

## 后训练和独评

~~~bash
python -m scripts.zh_post --source-dir "$SOURCE" --source-step "$STEP" --data "$OUT/data" \
  --output "$OUT/post" --stages preference rlvr
python -m scripts.stage_pipeline "$OUT/post/pipeline.json"
python -m scripts.zh_eval --suite "$OUT/data/test.jsonl" --tasks requirements --history self \
  --checkpoint-dir "$SOURCE" --step "$STEP" --max-new-tokens 768 --output "$OUT/requirements.json"
~~~

SOURCE 和 STEP 由调用方指定要使用的具体检查点。各次评测使用独立输出。后训练使用 train/dev 发布视图，--select 的组数仅控制 SFT 采样。没有闭式题时不选择 rlvr，没有偏好对时不选择 preference。tracks 的 RLVR 显式开启 mixed，按行使用 exact、json 或 zh_rubric。可在后训练配置中设置 reply_budget，默认 256。模板预算与门槛尚未实测。

zh_eval 默认只看非工具题，计算器题单独用 --mode tool，按 Engine 实际工具事件和最终答案判定。多轮应用题只对目标轮使用评分规则，self 使用模型生成的历史，gold 使用给定历史。模型自主预算示例为 --tasks adaptive --mode free --direct-limit 96 --max-new-tokens 256。模型以紧凑 JSON 的 mode 首字段声明 direct 才应用短预算，超限按截断计。完整预算须能放进上下文。--compare-with 使用相同协议比较闭式退步项和约束分下降项。开放题分数仅供人工抽查。

## 静态检查与验收状态

检查范围为 data/zh_skills/tracks.py 与各任务生成器 → publish.generate、_views、training_rows → scripts.zh_curriculum.freeze → local_recipe.build/replay → chat_sft，scripts.zh_post → stage_pipeline → DPO、RLVR 和 nanochat.rewards，scripts.zh_eval、zh_matrix → eval.zh_generation、zh_budget、zh_scoring。新增 tests/test_zh_tracks.py 及各方向的测试源码。

| 历史类别 | 影响及后续验收 | 结果 |
|---|---|---|
| CUDA 异步 | 沿用 Engine 和训练器，未改流与内存管理 | 未验证 |
| 数值 | 分项范围、极端输入、Loss、梯度范数 | 未验证 |
| 训练正确性 | 分组曝光、非空监督、实际参数与优化器更新 | 未验证 |
| 采样与边界 | 直答预算、EOS、上下文与工具事件 | 未验证 |
| KV 与注意力 | 沿用 Engine，需确认早停释放 | 未验证 |
| 检查点 | 数据摘要、RNG、精确续训与回滚 | 未验证 |
| 数据与词表 | 近重复、分区隔离、分词与遮罩 | 未验证 |
| 分布式 | 沿用原生通信，检查多 Rank 一致性 | 未验证 |
| 性能 | 单步耗时、吞吐、峰值显存对照 | 未验证 |

静态检查发现的 P0 接口风险包括通用场景新增默认字段后子类参数错位、原生 RLVR 默认 exact 不读取逐行判分规则。专项子类参数改用关键字，tracks 后训练显式选择 mixed。对应回归和真实入口均待执行。

状态为 **BLOCKED**。按要求未运行 Python、数据生成、测试、训练、推理或评测。执行测试数为 0，通过、失败、跳过、实际软件与 GPU 环境、数值、恢复、性能和模型效果均无实测结果。
