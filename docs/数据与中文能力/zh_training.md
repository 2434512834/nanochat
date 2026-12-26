# 中文文字能力训练与使用

按模块配比、专项后训练和独立评测见 [26–37 中文专项训练](zh_tracks.md)。

[能力清单和验收记录](../变更记录/zh_development.md) · [数据契约](zh_tasks.md) · [条件注入](zh_control.md) · [评测与盲评](zh_eval.md) · [中文泛化课程与过程监督](zh_generalization.md)

所有命令均留待后续授权运行。当前只交付代码和配置。使用 WSL Linux，在仓库根目录运行并激活项目虚拟环境。确保输出目录是新路径，正式训练与评测分开启动。下面的环境变量代表本地已有资源，不应改指别人的实验目录。

## 准备与短测

- TOKENIZER 为已发布的 tokenizer 目录，含规范 tokenizer.json。词表和摘要必须匹配目标模型。
- OUT 为本轮全新目录。SOURCE、STEP 指向要评测或继续训练的原生 checkpoint 目录和确切步数。
- 直接训练 SFT 时还需设置 NANOCHAT_BASE_DIR、TAG、PARENT_STEP，指向相应家族的检查点。若同名 SFT 输出已存在，先使用独立的实验根目录。已有实验仅走原有恢复入口。
- 训练固定种子 42。训练入口没有下载需求时可设置 NANOCHAT_OFFLINE=1。没有预期的 Tokenizer 或语料时先停下，不允许自动换成其他来源。

~~~bash
cd /mnt/d/nanochat
export NANOCHAT_OFFLINE=1
export OUT="$PWD/outputs/zh-course-v1"
: "${TOKENIZER:?set TOKENIZER to an existing tokenizer directory}"
python -m pytest -q tests/test_zh_task_groups.py tests/test_zh_publish.py tests/test_zh_eval.py tests/test_zh_context.py tests/test_conditional_embedding.py
python -m scripts.zh_smoke --tokenizer-dir "$TOKENIZER" --output "$OUT/smoke-plain"
python -m scripts.zh_smoke --tokenizer-dir "$TOKENIZER" --output "$OUT/smoke-condition" --conditional-embedding
~~~

微型配置见 [zh_smoke.json](../../runs/zh_smoke.json)。先发布四个小分区，冻结 8 个训练组曝光（含一次回放），再用独立临时语料、原有词表、CPU FP32、2 层、宽 128、4 个查询头和 2 个 KV 头训练两步 BASE。SFT 按有限配方跑一轮，更新数由实际装箱决定。窗口 1024 用于容纳完整中文多轮、结构化步骤及工具观察，超出上限直接拒绝。最终读取可恢复检查点，对 dev 的文字、精简、绑定题做短生成。短生成只查接口和截断。不要将这个入口用作模型质量验收。

## 发布与冻结

~~~bash
python -m scripts.zh_curriculum data --config runs/zh_formal.json --data "$OUT/data"
python -m scripts.zh_curriculum near --data "$OUT/data" --report "$OUT/near.json"
python -m scripts.zh_curriculum freeze --config runs/zh_formal.json --data "$OUT/data" \
  --tokenizer-dir "$TOKENIZER" --recipe "$OUT/epoch.json"
~~~

每步单独执行。near 只在后续审计时使用，可重复追加 --other-train PATH.jsonl 检查既有训练文件。它复用 eval.near_overlap 对每个用户轮次计算 NFKC 字符四元组 Jaccard 与包含关系，分区顺序为 train、dev、test、ood。有候选项时写报告并以非零状态退出。先人工排查相同来源、重复答案、同模板变形和预期共用短语，必要时调整生成参数并发布不同版本。未命中不能证明不存在语义泄漏，也没有覆盖未提供的历史语料。训练和冻结均不读取封存对话内容。

[正式课程](../../runs/zh_formal.json) 默认所有 11 个任务各生成 512 组训练、48 组开发及各 64 组测试和 OOD。数据和采样参数均为本次建议值，没有实测。可以通过 data.tasks 选择任务，并同步调整 mixture.weights 和阶段内的权重。支持按组采样或保留全部任务但设置部分权重为 0。显式阶段权重覆盖全局权重。切换任务或改变容量后应重新冻结。

* phases 按给定顺序执行。levels 指定新组难度，groups 指定新组数量。先用分数精确计算各任务份额，再按最大余数分配整数名额。replay 是额外回放的先前组数，受 max_exposures 限制。组内顺序随机化，一组不跨分区或课程阶段。原生装箱和多 rank 分发不承诺同组进入同一个梯度累积窗口。
* 前四段使用一至四级，第五段重采未使用过的三级和四级难题，回放先前内容。默认五级新组合只进入 OOD。若独立研究五级训练，可以在另一数据版本设置 generator.level=5 和相应 levels，不可把该版本的五级表现解释为未训练过该难度。
* 权重是组抽样权重，原生 CE 的有效监督归一化保持不变。不同任务的组大小和答案长度不同。可从 phase_stats 读取起止行、各任务实际组数、目标 Token 数和占比，从 distribution 读取来源、任务、子技能和难度，训练结束看元数据 sft_exposures.local_distribution 和 sft_coverage。需要硬性监督份额时用原生 mixture.coverage.supervised_shares、max_share_error 和 min_supervised_tokens。
* 原生 local-sft-v1 会再次调用 build 和 replay，核对配方摘要、清单、分区字节、Tokenizer、渲染结果和完整采样顺序。训练端仅投影消息及采样标识。test 和 ood 的答案、判分字段、工具状态、证据位置均不进入模型的预测输入。

## 正式链路和消融

以下是互相独立的运行选项。不要把不同方案顺序追加到同一实验输出。已有主干时可以直接选 SFT。这里按 CPT 父模型举例，目标模型需要支持配方的 4096 窗口。

~~~bash
python -m scripts.chat_sft --init-source=cpt --model-tag "$TAG" --model-step "$PARENT_STEP" \
  --load-optimizer=0 --sft-sampling-recipe "$OUT/epoch.json" --num-iterations=-1 \
  --isolate-conversations=1 --reset-conversation-positions=1 --chatcore-every=-1 \
  --max-seq-len=4096 --device-batch-size=1 --total-batch-size=65536 \
  --device-type=cuda --save-every=10 --cuda-graph=off
~~~

原生指令基线默认关闭条件表。独立对照在另一个全新运行目录、同一父权重、同一配方上追加 --conditional-embedding。SFT 续训保留相同配置，将 --model-step 换成 --resume-step 已提交步数。训练计划、精度、硬件与数据身份必须匹配，禁止只加载权重冒充精确续训。详见 [控制契约](zh_control.md)。

若选择完整链路，沿用 [formal_cycle](../../runs/formal_cycle.json) 及 [MID 配置](../../runs/mid_training.json)。需要准备原生正式数据、Parquet、MID 预算、固定门槛、冷启动和后续阶段数据。下面只展示显式命令。--plan 仅供后续查看。A800 训练还需要由实际语料和目标 Token 预算确定 MID_BUDGET，不得使用未校准的样例代替。

~~~bash
python -m scripts.launch_text a800 --plan --no-teacher --sft-local-recipe "$OUT/epoch.json" --run-dir "$OUT/full"
python -m scripts.launch_text a800 --run --no-teacher --sft-local-recipe "$OUT/epoch.json" \
  --mid-budget "$MID_BUDGET" --run-dir "$OUT/full"
~~~

- Tokenizer → BASE → Indexer → MID/CPT → SFT → Cold Start → Joint RLVR → Agent → 原有晋级和持续学习检查。中文冻结配方下，新运行会将已绑定的 Tokenizer 复制到空目录，并检查计划中的词表大小。已有快照只读核对。普通非中文配方继续沿用原有行为。
- 4060 Ti 的启动族为 rtx、--gpu-model 4060，3090 为 3090，A800 为 a800。前两者沿用已有小模型实验配置，不能以此宣称 D32 可在这些卡上完成训练。每个运行目录使用单独的配方和硬件记录。
- 原生启动器可通过 --qwen4-teacher 指定本地教师包，或 --distill TRAIN VALIDATION STEPS 指定离线数据，替代 --no-teacher。其他开关包括 --dpo 和已有 continual_config。教师、奖励头、偏好和 RLVR 均沿用原生格式和门槛。没有提供本地教师时不要启动真实蒸馏。
- 断点续训重新执行同一份参数和目录的命令，保留 plan.json、数据视图、优化器与所有 rank 状态。发生 SHA 漂移、门槛拒绝、非有限更新、预算耗尽、磁盘或显存不足时停止并保留现场，不能自动更换门槛或回退到不匹配的权重。

## 独立训练分支

实体实验要求原生 dense MHA/GQA、至少两层、无 dropout 和 MTP。现有 DSA 主干不能直接使用该注意力辅助目标。普通绑定 SFT 仍可走原有主干。证据位置从提示字符映射到真实 BPE 边界，监督查询限定在首个答案预测位或更早的提示内，拒绝未来来源、同 Token 交叠、错文档和超窗链接。跨 Token 的 copy 仅适用于整个答案与原文 Token 严格一致的记录。证据实验按 dev 选优后会评一次 test，属于后续正式运行。

~~~bash
python -m scripts.evidence_train --mode entity --data "$OUT/data/evidence" --output "$OUT/entity" \
  --source-dir "$SOURCE" --source-step "$STEP" --max-new-tokens 32
python -m scripts.reward_train --source-dir "$SOURCE" --source-step "$STEP" --kind pair \
  --train "$OUT/data/preference/train.jsonl" --validation "$OUT/data/preference/dev.jsonl" \
  --output "$OUT/reward.pt" --device cuda
python -m scripts.zh_post --source-dir "$SOURCE" --source-step "$STEP" --data "$OUT/data" \
  --config runs/zh_post.json --output "$OUT/post" --stages reasoning preference rlvr agent
python -m scripts.stage_pipeline "$OUT/post/pipeline.json"
~~~

证据对照模式 plain、entity、target、links、copy 分别表示只用回答、只加实体链接、只加来源链接、两类链接同时使用、逐 Token 复制对齐。各自选择独立目录。

[后训练配置](../../runs/zh_post.json) 只编译所选阶段，可单独使用。reasoning 在原生 distill 路由上使用完整推理示范的硬标签 CE。preference 用交换事实的负例跑 DPO。rlvr 只使用闭式 exact 行。agent 使用 Session 本地模拟、动作预算及独立私有动作数组。其余自然语言、写作、编程、工具演示都可直接经混合 SFT 训练。源 checkpoint 身份和各阶段 train/dev SHA 绑定到计划，重启使用同一 pipeline.json。后训练不会自动采用上面单独训练的 reward.pt。

## 评测与长上下文

~~~bash
python -m scripts.zh_eval --suite "$OUT/data/dev.jsonl" --checkpoint-dir "$SOURCE" --step "$STEP" \
  --mode free --history self --device-type cuda --output "$OUT/dev.json"
python -m scripts.zh_matrix --config runs/zh_eval.json --data-dir "$OUT/data" \
  --checkpoint-dir "$SOURCE" --step "$STEP" --device-type cuda --output-dir "$OUT/eval"
python -m scripts.zh_context plan --profile 4060ti --model-config "$MODEL_JSON" --output "$OUT/resources.json"
python -m scripts.zh_context evaluate --profile a800 --checkpoint-dir "$SOURCE" --step "$STEP" \
  --length 12288 --output "$OUT/context-12k.json"
~~~

正式矩阵会用到封存的 test 和 ood。每个模式、历史和适用种子写独立报告，全部完成才发布 matrix.json。--baseline-dir 比较相同协议的旧能力回退。条件模型可追加 --control-ablation。代码执行必须专门启用 --sandbox-code，要求已有隔离器。开放题由人工盲评。详见 [评测契约](zh_eval.md)。

[长上下文配置](../../runs/zh_context.json) 提供 2048、4096、8192、12288、32768、65536、131072、1048576。MODEL_JSON 是已导出的模型配置或 checkpoint 元数据。profile 可选 4060ti、3090、a800。plan 通过 meta GPT 和原生 KVCache 计算静态字节估算，预留 15% 容量。显存结果不含激活、注意力临时工作区、混合状态和分配器波动。AdamW 估算按每参数 16 字节，无法据此保证 Muon、ZeRO 或实际峰值。磁盘还需容纳原始语料、视图、快照、优化器、日志与临时检查点。正式启动前另走原有资源预检。

扩展沿用 extension_config，保留原模型 Native、High Base、Partial 几何；按已有约束选择 auto、native、linear、ntk、yarn。plan 对未超出静态训练估算、配置支持的更长目标给出 scripts.cpt_train 所需的 cpt_args，另需显式指定 --source-dir、--source-step、--output-dir。每次仅提升一档，使用 data/long长度 下的 train.jsonl、val.jsonl 以及 data/short 同名回放文件，各行含 text。计划只写文件，不启动进程。更大长度尤其 1M 必须另行确认架构和资源，当前无运行承诺。

evaluate 要求实际 checkpoint 已支持目标长度，保留短窗和选定历史基线窗口。--baseline 可指定此前长文本报告。单针位置、三针重组、跨段绑定、事实更新、多文档、对话与多步推理分别过门槛。摘要保留来源、响应和复核要点，由人工决定质量。没有基线时只给本次观察，不能得出能力保持结论。
