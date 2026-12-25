# 中文专项能力训练与评测

中文 AI 概念讲解、生活类比、连续追问和纠错可使用[知识讲解小样本课程](knowledge_zh.md)。该课程单独生成 MID/CPT 和 SFT 数据，沿用中文多轮评测与盲评入口。

`data.capability_tasks` 生成可直接交给现有 SFT 的中文合成数据，以及独立的自由生成评测集。它保留原生聊天模板、答案掩码和检查点。专项语料采用单独的生成器版本，原有可验证任务语料继续使用原加载协议。

| 能力 | 训练与验收 |
| --- | --- |
| 组合泛化 | 提取、倒序、加法各有单操作对照。训练、开发和测试使用不同的组合顺序，测试可分别报告单操作与未见组合的准确率。 |
| 对话记忆 | 同一对话中登记目标和干扰对象，再更新目标，最后分别追问当前值、历史值和干扰对象。评测记录每轮与整段成功率。 |
| 事实一致性与资料不足 | 每组沿用同一问题，分别给出原记录、替换后的记录、只有干扰记录的资料。验收同时看分项准确率和三例全对率。 |
| 实体绑定（`--binding`） | 给两个人分别分配取件码，或通过包裹所在的柜子查找取件码。每份记录分别询问两人，再改写两道问题。 |

## 生成与训练

```sh
python -m data.capability_tasks --output-dir capability-data --train-count 300 --dev-count 30 --test-count 60
python -m scripts.chat_sft --model-tag MODEL --model-step BASE_STEP --verifiable-task-dir capability-data --num-iterations 200
```

`manifest.json` 记录生成器版本、种子、组合顺序、行数及文件 SHA-256。加载训练数据时会复核文件哈希，并从版本与种子重建该分区的样本，校验题目和标签。记忆对话作为完整训练样本处理，超出上下文时整例跳过。

生成时加 `--binding` 可在每组增加 8 条单轮样本，也可与 `--everyday` 同用。单跳和两跳各有一对原问及一对改写，记录顺序随机。各分区使用不同的姓名、四位码和改写句式，保留共同的原问句式作对照。训练时使用 `--isolate-conversations=1 --reset-conversation-positions=1` 隔离装箱中的各条对话。

配合 `--binding --varied-queries` 可从 8 种训练问法中采样。对照实验应使用相同种子、样本数量和父检查点。生成器固定每份材料、问题对象和答案，开发集与测试集的哈希可直接对照。问法长度会影响装箱和每步监督量，比较时还需记录实际监督 Token 数。

## 自由生成与验收

先用开发集选择训练设置，锁定设置和检查点后再运行测试集。下例的 `DEV_SHA256` 取自 `manifest.json` 的 `evaluation.dev.sha256`。将文件和哈希切换到 `test` 即可进行最终评测。

```sh
python -m scripts.fixed_eval --source sft --model-tag MODEL --step SFT_STEP --suite capability-data/dev-eval.jsonl --suite-sha256 DEV_SHA256 --train-hashes capability-data/train-hashes.txt --history self --output capability-dev.json
```

- 分域准确率区分单操作、未见组合、记忆各轮、有依据回答、资料改写和资料不足。
- `episodes` 记录全对对话数和首个出错轮次。`--history self` 用模型自己的回答继续后续轮次，也可用 `gold` 历史定位错误传播。
- `contrasts` 汇总各类对照组的全对数。事实一致性每组三题，实体绑定每组两题，逐题独立生成。
- `binding` 分别报告 `binding_direct`、`binding_two_hop` 及其 `_rewrite` 版本。四位码按文本精确匹配，包括前导零。`both_accuracy` 是两问全对的组数占比，`both_correct_eos` 只统计两问全对且均正常结束的组数。`distractor_rate` 是误答另一人取件码的题数占比，`mixed_digits` 统计逐位取自两个取件码但与两者均不同的答案数。同一份记录的原问和改写共用 `family_id`，比较时按记录配对。
- 生成的训练哈希覆盖本语料的用户提示和历史前缀。已有 BASE 与其他训练来源还需要各自的污染审计。
- 语料中的资料不足是可监督的拒答行为。置信度概率校准、外部持久记忆和通用事实核查仍需独立协议和真实语料。

安装项目 CPU 与测试依赖后，可用 `uv run --extra cpu pytest data/tests/test_capability_tasks.py` 回归检查分区隔离、对照组评分和篡改拒绝。

设计参考了 CFQ 的组合留出、LoCoMo 的跨轮记忆测量，以及 SQuAD 2.0 的有答案／无答案设置。训练样本由本项目生成。

- [Google Research CFQ](https://github.com/google-research/google-research/tree/master/cfq)
- [Snap Research LoCoMo](https://github.com/snap-research/locomo)
- [Hugging Face SQuAD 2.0 数据说明](https://huggingface.co/datasets/rajpurkar/squad_v2)
