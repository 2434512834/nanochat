# 文字模型清单第四轮开发

## 修改前记录

已读[防复发规范](../regression-audit-policy.md)及相关审计记录，沿用[首轮逐行资料](llm_recheck_development.md)。第四轮开始时为 `main@969605f505095606950f5ed4fa35be52d92606be`，与本地 `github/main` 差异 0/0。Git 默认折叠目录计 145 个已修改文件及 179 个未跟踪条目。保留前几轮及同时进行中的修改和实验，尤其是模型、蒸馏、奖励、MID 及检查点。沿用上一轮只读环境清单，WSL2 Linux 6.18.58.1、Python 3.12、Torch 2.9.1+cu128、CUDA 12.8.90、Triton 3.5.1、pytest 8.4.2、RTX 4060 Ti、驱动 621.47。按用户要求先开发，不运行验证。

### 目标、路径、风险和后续验收计划

1. 第 112 行 MiniPLM。上轮缺少配对的同源分数。这次重读 [README](https://github.com/thu-coai/MiniPLM#difference-sampling)、[逐样本推断](https://github.com/thu-coai/MiniPLM/blob/main/pretrain/inferer.py#L186-L209) 和 [掩码平均损失](https://github.com/thu-coai/MiniPLM/blob/main/train_eval_utils/base_trainer.py#L227-L246)。README 公式写成了比值。[实际脚本](https://github.com/thu-coai/MiniPLM/blob/main/scripts/miniplm/difference_sampling/compute_difference_scores.py#L28) 计算小模型分数减大模型分数，[筛选脚本](https://github.com/thu-coai/MiniPLM/blob/main/scripts/miniplm/difference_sampling/construct_pretrain_data.py) 降序选取后按原顺序输出。对应文件内容短码依次为 `25c986891b`、`243fb5d0a8`、`2c67c97a4f`、`d51d4288b2`、`1b69805708`。

   拟新增 `scripts.select_cpt_data` → `nanochat/corpus/difference.py` → 两个本地原生检查点依次加载 → SplitGuard 与 CorpusWindows → GPT 原生投影和分块 CE → 逐文档对齐 → 选出独立的 CPT JSONL。显式指定教师和参考角色，按参考减教师的平均负对数似然降序。保留文档和行顺序，避免在 GPU 同时常驻两个模型。风险包括文档错配、分词或掩码不一致、尾窗偏权、重复监督、非有限值、泄漏和覆盖旧输出。计划对照手工 CE、窗口覆盖、分词器冲突、换行和文件漂移、边界并列、完整 CLI、输出再被 CPT 读取及实际选数效果。
2. 第 111、141、149、180 行。长回复的 `--kd-active-only` 仍会在学生前向和反向保留大量词表行。拟通过 `scripts.distill_train/cpt_train`、`mid_train` → `stage_options` → `objectives.make_objective` → `teachers/distillation` 增加可选分块和重计算。风险包括尾块分母、教师冻结、Top-K 舍入和反向闭包。待测三种 KL、软硬混合、条件教师、更新、恢复与多卡。
3. 第 58、71 行。过程奖励当前多次计算累积前缀。拟在 `scripts/reward_train.py` → `nanochat/readout.py` → `eval/reward_eval.py` 与 `scripts/rlvr_train.py` 中，让严格相容的前缀共享因果隐藏状态。必须逐步按真实模板分词，保留原标签、均值区间和最小奖励。待测 BPE 边界变化、EOS、非有限值、无未来信息、旧头和稠密模型约束。
4. 第 85、125、132 行。`nanochat/campaign.py` 的正式接受路径 → `checkpoint_manager.py` 选档、加载和逐 rank 检查。旧流程重复扫描完整模型和分片。拟保留候选与终验两次独立检查，终验内按同一份清单复用已核验的文件。风险包括并发替换、漏检非零分片和内存映射生命周期。待对照损坏、错序、清单变化、文件读取次数和真实多分片。各进程看到的存储可能不同，常规分布式恢复维持原核验范围。

后续应在 WSL 中以相同权重、数据、设备、种子及精度进行定向、回归和真实入口对照。按九类风险比对数值、梯度、更新、RNG、轨迹和异常传播，预热并同步后测峰值主机与设备内存、磁盘读取量、吞吐和耗时。效果均待实测。

实施中补充。单独传入入选文件时原生 CPT 只记录该文件的身份。拟在 `training_routes/stage_options.py` 与 `scripts/stage_train.py` 的主训练源增加可选 `--selection-manifest`，装载后、去重前核对实际训练文件、行数、有效标签数、分词器和分数清单，将来源摘要写进原恢复契约。只接收同目录固定名称的分数文件，不按清单内容打开原文或外部模型。风险是多处发布结果混用、旧配置兼容性和额外 I/O，需覆盖文件替换、缺失分数、不匹配的验证集和重启后契约漂移。

## 开发交付记录

### 1. 修改摘要

| 原表行号 | 变化 | 入口 |
|---|---|---|
| 112 | 新增双模型文档差分筛选，独立输出入选语料和逐行分数。可把结果绑定到 CPT 主训练源。 | [select_cpt_data](../../scripts/select_cpt_data.py) 和 [CPT 主流程](../../scripts/stage_train.py) 的 `--selection-manifest` |
| 111、141、149、180 | 只为有效标签分块计算教师和学生的全词表目标，反向重算投影和损失。 | `scripts.distill_train`、`scripts.cpt_train` 的 `--kd-active-only --kd-chunk-size N`，或 MID 的 `kd_chunk_size` |
| 58、71 | 严格相容的多步骤过程奖励共用一条因果序列前向，保留每一步的标签和平均值。 | [reward_train](../../scripts/reward_train.py) 的 `--kind process --share-process-prefixes` |
| 10、85、125、132 | BASE、SFT 正式验收减少重复全量散列，保留每个优化器分片内容检查。新失败会阻止复用旧的成功报告。 | [Campaign.accept](../../nanochat/campaign.py) 自动使用 |

上游对照包括 [Mistral 掩码归一化](https://github.com/mistralai/mistral-finetune/blob/main/finetune/loss.py#L7)、[Qwen2 位置选择](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen2/modeling_qwen2.py#L458)、[E5 有效位置池化](https://github.com/microsoft/unilm/blob/master/e5/utils.py#L45-L67) 与 [ColossalAI 检查点加载](https://github.com/hpcaitech/ColossalAI/blob/main/colossalai/booster/booster.py#L352-L370)。分块重算、因果前缀分组和单次终验内的清单复用由本地调用链决定。未直接引入外部模型、权重或依赖。

### 2. 影响范围、用法与边界

#### 文档筛选

[实现](../../nanochat/corpus/difference.py)使用两个明确指定的本地原生检查点。以下为 WSL 参数示例，路径、步号、窗口和保留率仅作说明，本轮没有执行。

```bash
python -m scripts.select_cpt_data \
  --train data/train.jsonl --validation data/val.jsonl \
  --reference-dir runs/reference --reference-step 1000 \
  --teacher-dir runs/teacher --teacher-step 2000 \
  --max-seq-len 2048 --projection-chunk 128 --keep-ratio 0.5 \
  --device cuda --output-dir outputs/selected_cpt
```

1. 每条记录是一个含 `text` 的训练文档。若声明了 `split`，必须为 `train`。可重复提供 `--validation`，读取留出文档的规范化文本和来源标识，交叉重叠时拒绝整次筛选。未提供的留出集无法检查，当前检查不覆盖语义改写。
2. 两个不同检查点按参考、教师的顺序独立读取同一输入。角色由参数指定，不按模型大小自动交换。要求分词器指纹、词表、文件摘要、物理行、逐行字节摘要、窗口的输入与已移位标签摘要、有效目标数一致。使用相同的上下文上限、精度策略和 SDPA。行内 `context_tokens`、`overlap_tokens` 沿用 CPT 规则。首窗从 BOS 开始，续窗带前一词元，左侧重叠只作上下文。
3. 各窗按有效词元计算全词表交叉熵，累加后除以文档总有效词元数。分数为参考模型平均损失减教师模型平均损失，正值表示教师在该文档上损失更低。分数大不能证明文本质量高。按分数降序选择 `floor(文档数 × keep_ratio)` 条，同分优先原始行号小的记录。零条时拒绝发布。比例控制文档数，实际保留词元数另记。
4. 分数暂存到磁盘 SQLite 表，按原文档顺序写出 `train.jsonl` 和 `scores.jsonl`，清单为 `manifest.json`。输出文档保留原行字节和附加元数据，空行不参与排名。源文件漂移、非有限损失或目标目录已存在时不发布新结果。原始文件和现有配方保持不变。
5. CPT 可用 `--train outputs/selected_cpt/train.jsonl --selection-manifest outputs/selected_cpt/manifest.json`。清单选项会核对实际训练文件、文档及词元计数、当前分词器和同目录分数文件。若筛选时登记过留出集，CPT 主验证文件须在其中。清单与分数摘要及两模型 ID 随输入写入续训契约。此绑定用于发现意外混用，无法替代可信来源签名。训练窗口可自行设置，筛选时的上限仅约束两套打分。

#### 训练和奖励

- [蒸馏分块](../../nanochat/training_routes/distillation.py)的 N 是每块有效位置数，默认 0。适用于同词表、已启用有效位置投影的教师。支持正向、反向、Top-K、软硬标签混合、路由混合教师和自蒸馏。非零值写入恢复配置，MID 只允许在 KD 阶段设置，自动打开有效位置投影。旧的硬标签 `--loss-chunk-size` 和异词表路线保持独立。末块按实际有效行占比合并。分块会增加反向重计算，多教师仍需保留各自选中的隐藏行。
- [过程奖励](../../nanochat/readout.py)保持每步独立分词。只有提示边界相同、词元严格延伸且已去除当前终止标记的前缀才共享，BPE 跨步变化会拆分。提示、结束符、填充不进入均值。[独立评测](../../eval/reward_eval.py)和 [RLVR](../../scripts/rlvr_train.py) 从奖励头继承该设置，旧头保持逐步计算。训练和评测记录实际序列、前向和特征数。仅限稠密因果 GPT 评估模式，排除专家、DSA、QSA 及混合注意力。低精度舍入仍可能影响临界奖励。

#### 检查点

[加载器](../../nanochat/checkpoint_manager.py)在 Campaign 终验中要求与选档元数据一致，按整份清单检查文件后逐一映射各分片，核对 rank、检查点 ID 和优化器结构，读后再次对照元数据和文件身份。候选选择、终验和单独的 SFT 推理仍各自独立。没有假设各机器同名路径一定共享同一文件，常规多机恢复的校验范围不变。未改存档格式。

### 3. 九类历史风险

| 类别 | 静态处置与后续验收重点 | 状态 |
|---|---|---|
| CUDA 生命周期 | 模型按顺序加载，教师分块重算显式传入切片。检查分配器保留量、采集图和预取流。 | 未验证 |
| 数值稳定性 | 文档损失按有效词元汇总，拒绝非有限值。对照极值、低精度并列、Top-K、尾块和最小奖励。 | 未验证 |
| 各阶段训练 | 仅显式启用筛选交接、分块蒸馏和奖励复用。待比较样本权重、更新次数和模型质量。 | 未验证 |
| 采样与上下文 | 保留窗口首词和重叠掩码，按完整前缀比较。待测空输入、跨窗、重分词及最大长度。 | 未验证 |
| KV 和注意力 | 过程评分要求严格因果，未改 KV 写入。待测未来词变化、注意力后端和批形状。 | 未验证 |
| 检查点与完整性 | 保存清单摘要及非默认参数，终验保留独立分片检查。待测数据替换、恢复漂移和旧报告。 | 未验证 |
| 数据与分词 | 显式绑定原行、窗口、标签与分词身份。待测相同词表大小不同顺序、重叠来源及物理行号。 | 未验证 |
| 分布式与优化器 | 维持原训练归约，按有效行合并分块。待测多进程更新、坏分片、映射生命周期和恢复。 | 未验证 |
| 性能与质量 | 两次模型打分、SQLite、额外读盘与重计算均有成本。需单独测量筛选投入和后续训练收益。 | 未验证 |

### 4. 新发现问题与分级

- P1 风险包括差分方向反转、窗口或分母错位、奖励读取未来信息、验收复用旧成功掩盖新故障。已在代码中增加显式角色、配对摘要、前缀边界及当前错误检查。
- P2 风险包括小块重算变慢、多教师隐藏状态峰值、稀少可共享前缀、文档比例偏向长文本或特定领域。保留原路径及可审查记录。未运行复现，暂无运行证据支持 P0 或 P3 结论。

### 5. 测试结果

本轮只读查阅基线、代码、上游源码和资料，并编写实现、测试源码与记录。未执行验证命令、测试收集、编译、静态检查器、数据筛选、训练、推理、模型加载或性能基准。实际运行用例 0。未产生通过、失败或跳过统计。

待执行的回归源码有 [文档差分和 CPT 交接](../../tests/test_cpt_difference.py)、[分块蒸馏](../../tests/test_kd_chunking.py)、[过程前缀](../../tests/test_process_prefixes.py)、[Campaign 多分片读取](../../tests/test_campaign_shard_inspection.py)。

### 6. 数值正确性

损失、梯度、梯度范数、参数更新、优化器状态、RNG、检查点恢复、数据排序及奖励分数均未验证。

### 7. 性能对照

原实现与新实现的吞吐、峰值主机内存与显存、磁盘用量、运行时间、变化百分比和最终训练质量均未测量。各优化的适用场景与开销为源码判断。

### 8. 最终结论

**BLOCKED**。第四轮开发已写入工作区。用户要求暂缓验证，正确性、恢复与性能验收仍待执行。未提交或发布。
