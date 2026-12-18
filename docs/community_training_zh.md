# 开源训练路线补充与复现方法

WSL 项目根目录执行，先运行 `source .venv/bin/activate`。下文 SOURCE 和 STEP 代表已验证的 nanochat 检查点目录与步号。各输出使用新目录，测试样例与正式训练数据分开存放。

## 参考实现

按算法思路用原生训练接口独立实现。没有复制上游源码或引入整套外部训练框架。下列 SHA 为本次读取的文件 blob，供核对参考版本。

| 来源 | 参考内容 | 本地差异 |
|---|---|---|
| [DataTrove 连续句去重](https://github.com/huggingface/datatrove/blob/main/src/datatrove/pipeline/dedup/sentence_dedup.py) | 连续句窗口，58482a1b1d6a26224afdc18068e991328d4c88bb | 使用对话轮次边界，保留命中行供复核 |
| [TRL GRPOTrainer](https://github.com/huggingface/trl/blob/main/trl/trainer/grpo_trainer.py) 和 [HF GRPO 说明](https://huggingface.co/docs/trl/grpo_trainer) | 同题多回答的相对优势，841305bfb2dc4ef513c22fcef7f21d43e6bb995f | 单次同策略梯度更新，无 PPO 比率裁剪、多轮复用或 KL 正则 |
| [Transformers Trainer 回调](https://github.com/huggingface/transformers/blob/main/src/transformers/trainer_callback.py) | 按连续未改善次数停止，598f24a604c9bcb1acec6341be13ac3ad8a2aa5a | 读取同协议开发记录并离线建议停止，不改权重 |
| [Compute-Optimal 论文](https://arxiv.org/abs/2203.15556) | 数据与参数规模联合考虑 | 小网格最小二乘拟合，不能复现论文训练预算或精度 |
| [Responses API](https://platform.openai.com/docs/api-reference/responses/create) | JSON Schema 结构化判定 | 仅显式指定远端模型时发送内容，无默认外部请求 |

## LCCC 局部重复

```bash
python -m scripts.turn_audit /mnt/d/LLM数据集/LCCC-base-split --width 2 --review outputs/turn-review.jsonl
```

按 NFC 及空白规范化，拼接连续 N 轮并保留边界。先索引 test，再对比 valid，最后扫描 train。任何相邻两轮均计算，包含回答到下一问题的组合。复查文件行号从 1 开始。原始内容摘要按紧凑 UTF-8 JSON 数组计算。报告中的 test 命中为零是扫描次序造成的，不能据此宣称测试集完全隔离。

真实 LCCC-base 扫描覆盖 6,850,506 条。训练集 13,253,214 个连续两轮窗口中 743 个命中，涉及 667 条记录，其中 493 条命中 valid，176 条命中 test，2 条同时命中。valid 中 61 条命中 test。复查清单共 728 行。命中并不直接等于评测泄漏，不能按此自动删除寒暄等自然重复语句。该方法无法检出同义改写。

## 质量模型与奖励校验

```bash
python -m scripts.reward_train --source-dir "$SOURCE" --source-step "$STEP" --kind quality \
  --train quality-train.jsonl --validation quality-dev.jsonl --output quality.pt
python -m scripts.reward_eval --source-dir "$SOURCE" --source-step "$STEP" --head quality.pt --data quality-holdout.jsonl
python -m scripts.reward_eval --source-dir "$SOURCE" --source-step "$STEP" --head quality.pt --data documents.jsonl --rank-output ranked.jsonl
```

质量标注每行包含 text 与二值 label，训练集需要两类。排序可只提供 text。冻结 GPT 主干，文档隐状态取均值，线性头学习标签。适合经过审核的小型批次。当前读入整批文本与特征，超长文档拒绝处理，不能直接输入全部 LCCC。实际排序效果依赖主干和标注，未训练可交付的正式质量权重。

独立评测支持 quality、pair、outcome、process。拒绝与头部训练和验证文本摘要重复的输入。提供 BCE、准确率、Brier 及十档 ECE。pair 交换顺序对称计分，n 为两个方向的数量，rows 为原始题数。ECE 是偏差测量，不会自动校准模型。

## 中文审核

```bash
python -m scripts.judge_zh candidates.jsonl reviews.jsonl --local "$TEACHER" --step "$TEACHER_STEP" --limit 100
python -m scripts.review_zh --candidates candidates.jsonl --reviews reviews.jsonl --output approved
```

输入来自 scripts.review_zh 生成的训练候选或 scripts.dialogue_zh 的生成评测。开发集判定仅供评测。输出为审核者报告的版本、评分、原因和摘要。审核器不依赖训练答案作为判定条件。身份基于声明或检查点 ID，不能证明审核者绝对独立。缓存保存在输出同级 .review_cache，包含审核依据。

显式将本地参数换成 `--openai-model MODEL` 会通过 OPENAI_API_KEY 发送对话、回答和可选参考答案到 OpenAI，可能产生费用。仅使用获授权且适宜发送的数据。上限控制输入行数，每行最多尝试三次。未执行真实付费请求。批量审核为串行调用，不使用 Batch API。

## 可验证奖励与阶段晋级

```bash
python -m scripts.rlvr_train --source-dir "$SOURCE" --source-step "$STEP" --output-dir outputs/rlvr-run \
  --train train.jsonl --validation dev.jsonl --steps 10 --group-size 4 --reply-budget 128 \
  --advantage grpo --verifier exact --device cpu
```

输入支持 prompt 配 answer 或 response，或以 assistant 结束的 messages。可用 data.verifiable_tasks 与 data.capability_tasks 生成的 train、dev 文件。训练禁止显式 test/dev 行，验证禁止显式 test 行。多轮输入仅训练末轮回答。numeric_last 要求金标为数值，抽取回答末尾出现的数字。此规则不判断推理过程，不宜用于开放问答。

可加 `--online-reward HEAD.pt` 指定基于同一源权重训练的 outcome 或 process 头。主规则正确得 1 分，辅助奖励最高 0.25 分。过程模式按换行切分，评分取累计前缀最低值，超过 32 步或存在空步骤不加分。未结束、无效输出不给奖励。一个更新的所有组均无差异时中止。每组按序列总对数概率计算梯度，存在长度偏差风险。

stage_pipeline 现支持 mode 为 rlvr 的阶段。可给 validation 配置 verified_accuracy 的 min 门槛，测量贪心生成通过率，独立于教师强制损失。原有 CPT、distill、DPO 配方保持可用。

formal 清单可增加顶层 dev_gate，字段包括 suite、sha256、min_accuracy、max_drop，以及可选 device 与 max_new_tokens。使用固定开发集和事先登记的 SHA256。初始源和每个阶段均执行同一 scripts.fixed_eval，比较标准化准确率与初始模型的差值，任一门槛未达到便停止晋级。报告保留在清单同级 dev-eval-* 目录。候选权重不删除。使用 fixed 分组，unseen 分组还需训练摘要证明，请独立运行 fixed_eval 验证。不同上下文长度的扩窗实验不宜在同一固定协议下直接比较。

单独评测任何兼容检查点时可使用 `python -m scripts.fixed_eval --checkpoint-dir DIR --step N --suite FILE --suite-sha256 HASH --output REPORT`。不必移动权重到既有模型族目录。现有 BASE、SFT、GSM8K RL、RSI 仍有各自的训练入口。

## 训练预算与数据权重

```bash
python -m scripts.training_plan scaling runs.json --flops 6e15
python -m scripts.training_plan select checkpoints.json --patience 3
python -m scripts.training_plan schedule tasks.json > schedule.json
```

输入为 JSON 数组，split 均为 dev。

- scaling 每行提供 protocol、params、tokens、loss。至少 6 个不同组合、各 3 档参数量与训练量。同一评测、分词器、数据配方须用同一协议标识。用正系数损失模型与约 6ND 的稠密 Transformer 成本近似，指数在 0.05 至 0.8 间搜索。输出拟合误差和是否外推。结果仅建议，不能当成硬件实测最优值。
- select 每行提供 protocol、step、loss、checkpoint_id、passed。按步号递增，选择通过验收且损失最低的记录，连续未改善时停止扫描。不比较不同训练目标的 loss，不执行文件移动。
- schedule 每行提供 task、weight、accuracy。必须含 train。按原权重乘以 2 减准确率的结果后归一化。输出对接下一轮 --sampling-schedule，附加任务用 --task 指定。使用独立开发集，不向训练输入复制验证样本。

