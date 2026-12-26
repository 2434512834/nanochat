# 按订单和语料控制长上下文训练

从 WSL 项目根目录运行。复制 [上下文训练清单](../../runs/context_curriculum.example.json)，根据实际路径、算力、模型规模和验证基线调整。该模板单独用于预训练和上下文扩展，默认从 2048 开始，结束于 131072。不会自动启动百万 Token 训练。

```bash
cp runs/context_curriculum.example.json runs/my_context.json
# 编辑 my_context.json 的数据路径和新 run_dir 后执行
.venv/bin/python -m scripts.stage_pipeline runs/my_context.json
```

## 语料和订单

基础预训练沿用原有 Parquet 加载器和 --max-seq-len。以下切分控制用于 CPT 和 context 阶段。每个 JSONL 文件一行一个独立文本，在训练进程加载数据时用当前检查点的分词器切分，不修改原文件。

```jsonl
{"order_id":"sale-001","text":"第一笔订单的完整对话和记录……","context_tokens":2048,"overlap_tokens":128}
{"order_id":"sale-002","text":"另一笔订单的完整记录……"}
```

- order_id 可省略。相同订单 ID 即使正文不同也不能同时进入训练和验证集。正式流水线会在原生训练阶段之间做交叉检查。多行不会自动拼成一个订单，需共同推理的片段应按顺序放在同一行的 text 中。
- --corpus-context 接收三个值，依次为语料名、窗口上限和重叠 Token 数。语料名支持 train、validation、replay、replay_validation 和 --task 命名的数据集。可以重复指定不同的语料名。
- 单条 context_tokens 可下调所在线路的上限，overlap_tokens 可覆盖重叠设置。未配置语料规则时默认按本阶段上限切分且不重叠。要求 0 ≤ 重叠 < 单条窗口 ≤ 语料上限 ≤ 当前上下文。
- 超长文本按窗口减去重叠量向前移动。重叠部分用于提供上文，标签设为 -100，不会重复监督。最后一个不足窗口的片段保留。抽样以切分后的片段为单位，长订单通常产生更多片段。短订单不会被拼接来凑长度。
- 不等长窗口或重叠切分不能与 CPT 的 FIM 重排同时使用。将 FIM 放在独立阶段。恢复训练时保持语料文件、参数和采样安排不变。

## 已有模型单阶段扩展

示例假设源模型的训练长度为 2048。路径和步数需改成实际值。

```bash
.venv/bin/python -m scripts.cpt_train \
  --source-dir outputs/base_checkpoints/stage1 --source-step 2000 \
  --output-dir outputs/ctx4096 --extend-context-to 4096 --steps 100 \
  --train data/long4096/train.jsonl --validation data/long4096/val.jsonl \
  --replay data/short/train.jsonl --replay-validation data/short/val.jsonl \
  --replay-fraction 0.2 --corpus-context train 4096 256 \
  --corpus-context validation 4096 256 --corpus-context replay 2048 0 \
  --corpus-context replay_validation 2048 0 --data-guard reject
```

单阶段命令只执行训练和损失评测。要自动执行下列能力检查，请使用带 context_checks 的 v2 清单。示例中的 0.2 是抽取短片段的概率，实际 Token 占比由片段长度决定。额外语料可以使用 --task code data/code.jsonl 搭配 --corpus-context code 4096 128 和 --sampling-schedule。显式调度优先于 replay-fraction，权重表需包含所有参与抽样的数据集。

## 阶段验收

| 长度 | 除首、中、尾检索之外的任务 |
| --- | --- |
| 2048 | 语言建模验证、基础关系追踪 |
| 4096 | 多轮订单变更与追加数量 |
| 8192 | 跨段人物、地点和物品关系 |
| 16384 | 跨段落预算余额推理 |
| 32768 | 关联合同、采购单和发票 |
| 65536 | 跨位置函数调用计算 |
| 131072 | 串并行任务耗时推理 |
| 1048576 | 可选研究长度，使用检索与长程规划探测 |

每次检查重新加载候选检查点，生成固定种子的同类干扰材料。窗口包括输出预算。例如 131072 的窗口预留 16 个生成 Token，输入恰好 131056 个 Token。以完整输入和实际生成检查可运行性，分别计算头部、中部、尾部检索率和综合题正确率。只接受正常结束且整数答案正确的输出。测试使用合成材料，不能等同真实仓库、真实多文档业务或完整长上下文能力认证。

模板每类出 8 题。每个检索位置至少答对 6 题，综合题至少答对 5 题。每次扩展同时重测所有历史长度，同一题型相对历史最高分最多下降 0.125。输入指纹必须一致。基础固定开发集也独立评测。CPT 长验证集与短回放验证集各自限制损失上升不超过 0.05，满窗口训练片段占比至少 25%。这些都是可调的实验阈值。

如果新阶段未通过，训练停止，promoted.json 仍指向上一份通过的检查点。不会把失败权重写回源模型。修改清单需使用新的 run_dir。

- context-N.json 记录检查点、各长度、证据位置、输入指纹、预测与失败项。
- decision-N.json 记录晋级结果。best.json 仍按共同的固定开发集平均分选择，可能来自较短阶段。取最长已通过模型时查看 promoted.json 和相应的 context-N.json。
- 检查点 stage_training.corpus_windows 按语料与窗口记录装载时的行数、切片数、有效目标数和满窗口数。stage_training.exposure 记录实际更新消耗的片段及 Token 数，包括 corpus/语料名/sequences 和 corpus/语料名/tokens。

示例不包含实际训练语料。128K 和百万长度仍需要对应长度的单条训练与验证材料、合适的注意力后端和计算资源。若研究 1M，在 131072 后新增 context 阶段，设置 --extend-context-to=1048576 并同步更新语料路径和对应窗口。

## Base 滑动窗口与 8K 课程

[8K 示例清单](../../runs/context_8k.example.json) 复用现有流水线。准备好清单中的 Base Parquet、4K 和 8K 长文 JSONL、短文回放集及各自独立的验证集后，在 WSL 项目根目录运行以下命令。清单会从分词器开始训练，示例步数和检查阈值需要按算力、数据量与已有基线校准。

```bash
.venv/bin/python -m scripts.stage_pipeline runs/context_8k.example.json
```

单独启动 Base 新训练时，也可在原命令追加以下参数。

```bash
--max-seq-len=2048 --independent-documents --fair-packing --context-overlap=256 --long-doc-fraction=0.6
```

- 滑窗保留最近 256 个正文 Token，每个后续完整窗口新增 1792 个目标。前缀仍参与注意力，重复目标设为 -1。尾段不会因行末剩余空间不足而被切碎。分段不会保留整个上一个窗口的注意力状态。短文不会为了凑长文而拼成同一篇文档。
- 长文按正文长度大于当前窗口定义。调度器在每行开头按新正文 Token 的欠额选择长文桶或短文桶，桶内选最早进入的文档。每 16 行保留一次队首优先，桶为空则回退。0.6 是每卡软目标，受缓冲区、语料和行内补齐影响。完整遍历有限数据集时不会改变总量。fair 会将未完成的长文移到队尾。
- 两个参数默认关闭，旧检查点维持原策略。续训自动恢复窗口参数、下一个新目标偏移及调度状态。验证保留原始无重叠切分，方便比较同一数据上的 BPB。4K 和 8K 阶段各用 256 Token 重叠和 20% 短文回放，沿用阶段训练的标签掩码和长距离检索、理解、短上下文回归检查。
- 启用滑窗或长度调度时，查看运行目录 events.jsonl 的 update 事件中 packing_stats（首步、每百步和最后一步）。long_body_share 是长文新正文占比，overlap_slot_share 是重叠占用的比例，valid_slot_share 是有效目标占比，continuation_chunks 是跨窗口续段数。segment_p50_upper、segment_p90_upper、segment_p99_upper 为按新正文目标加权的连续片段长度分位数上界，使用 32 个等宽桶，包含重叠前缀。与 mean_fetch_ms 及 train/valid_tok_per_sec 一起看。
- context_validation 事件按自最近 BOS 以来的正文长度记录每个有效目标的平均损失（自然对数）与目标数。桶下界为 0、256、512、1024、2048、4096、8192，空桶省略。分桶损失反映预测难度，长距离能力另看 context_checks 的检索和理解结果。

### 固定预算检查

WSL CPU 合成语料按 8192、1024、511、512、256、2048 重复 256 组。独立文档、fair、批量 4、窗口 2048、缓冲区 128、分词批量 64，取前 64 批共 524288 个位置。三组均无裁剪和短文碎片。

| 配置 | 新正文目标 | 长文目标占比 | 重叠位置 |
| --- | ---: | ---: | ---: |
| 无重叠 | 507841 | 46.38% | 0 |
| 重叠 256 | 494529 | 44.93% | 13312 |
| 重叠 256，长文目标 60% | 486611 | 59.71% | 25856 |

此例中增加长文曝光和边界上下文降低了固定预算内的新目标数。需要结合实际训练吞吐和长距离评测决定配置。
