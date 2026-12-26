# 中文 AI 知识讲解小样本课程

这组样例用于开发中文知识问答、类比、追问和纠错流程。它不会自动进入正式训练。
原始材料提到的压缩包未随文本提供。这里的[主题](../../data/knowledge_zh.json)和
[诊断题](../../eval/knowledge_zh.jsonl)为新编合成示例，尚未经独立事实审校。

| 用途 | 内容 |
|---|---|
| 训练 | 12 个主题，每个有一段科普正文、标准问答、通俗问答和一段追问。共 36 段对话，49 次助手回复 |
| 开发 | 过拟合和知识蒸馏两个独立主题，共 2 段正文、6 段对话、8 次助手回复 |
| 诊断 | 4 道唯一短答题和 8 组开放题，共 18 轮。其中一段包含首次提问和五次追问 |

诊断题刻意复用部分训练概念，考查换问法、改变条件和跨概念应用。不能据此声称模型已掌握未见领域知识。
解释难度通过自然语言指令表达，与精简档位分开。短回答也可能难懂。

## 生成和训练

以下为后续在 WSL Linux 仓库根目录使用的命令，本次未执行。请选新目录和新输出标签。
`BASE_TAG`、`BASE_STEP` 指向已有原生 BASE 检查点，`SFT_TAG` 标识新实验。
配置环境中的 tokenizer 必须与父检查点一致，示例假定支持 2048 上下文和单进程。

```bash
DATA=artifacts/knowledge-zh-v1
python -m data.knowledge_zh --output-dir "$DATA"
python -m nanochat.local_recipe "$DATA/mixture.json" "$DATA/epoch.json" --max-seq-len 2048
python -m scripts.chat_sft --init-source base --init-model-tag "$BASE_TAG" --model-step "$BASE_STEP" \
  --model-tag "$SFT_TAG" --load-optimizer 0 --sft-sampling-recipe "$DATA/epoch.json" \
  --num-iterations=-1 --chatcore-every=-1 --max-seq-len 2048 --device-batch-size 1 \
  --total-batch-size 2048 --isolate-conversations 1 --reset-conversation-positions 1 \
  --eval-tokens 2048 --sft-task-diagnostics
```

- `mid/knowledge.jsonl` 和 `mid/knowledge_val.jsonl` 是独立的训练和验证正文。可用于[领域继续预训练](../训练方法/training_stages.md)的 `--train` 与 `--validation`，或在新 MID 配置里指定这两条路径。不会改写 KDConv、通用回放或原始配方。上例从 BASE 直接做 SFT。
- `sft/train.jsonl` 和 `sft/dev.jsonl` 只含各自分区的对话和来源元数据。`mixture.json` 记录绝对路径和文件 SHA256。移动目录后请重新生成。`epoch.json` 按实际分词器冻结单轮采样计划，原生渲染器监督各轮助手正文和结束标记。
- `cases.jsonl` 是诊断题快照，摘要在 `manifest.json` 中。评测数据、答案和评分表不得混入训练。扩展时用 `--topics`、`--cases` 传入同格式文件，为每个知识点分配唯一 ID。所有相关表述在同一分区，追问数组按用户和助手交替，至少两轮。
- 发布时检查规范化重复文本，并用仓库的 4 字符片段重合度检查留出问题与此前分区的用户问题和正文，阈值 0.8，连续包含检查最短 12 字符。不能排除同义改写、其他语料或分词器训练污染。发布前复查输入字节，目标已存在时拒绝覆盖。

## 独立评测与盲评

锁定检查点后设置 `CKPT` 为对应检查点目录，`STEP` 为保存步数。两次比较应沿用同一份题库、生成预算和协议。
评测使用模型自己生成的历史。多轮预算须覆盖累积历史、当前提问、回复和结束标记。

```bash
SHA=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["files"]["cases.jsonl"])' "$DATA/manifest.json")
python -m scripts.zh_eval --suite "$DATA/cases.jsonl" --suite-sha256 "$SHA" \
  --checkpoint-dir "$CKPT" --step "$STEP" --mode free --history self \
  --max-new-tokens 192 --output "$DATA/predictions.json"
python -m eval.faithfulness_review "$DATA/review" --prepare "$DATA/predictions.json" --explanations
```

短答题要求正常结束且答案精确匹配。开放题的 `correct` 留空，不能把字符串相等、篇幅或正常结束当作语义正确。
只向评审提供 `review/ballot.jsonl`。在副本 `rated.jsonl` 中仅改 `ratings`，按轮填写 `true` 或 `false`，不适用项留 `null`，每条至少评价一个维度。

| 维度 | 判断依据 |
|---|---|
| `factually_correct` | 结论、计算和适用条件准确，资料不足时坦承无法确定 |
| `understandable_to_audience` | 目标读者能跟上关键步骤，生词有解释 |
| `example_appropriate` | 例子能说明原理，类比没有引入错误推论 |
| `followup_coherent` | 正确承接前文和新条件，遇到错误前提能纠正 |

```bash
python -m eval.faithfulness_review "$DATA/review" --score "$DATA/rated.jsonl"
```

汇总按适用条数分别计算各维度的比例。建议同时报告分母和截断率。
`--explanations` 只影响制作评分表，评分阶段从私有映射读取版本。旧表保留原有维度。

## 本次开发记录

基线为 `main` 的 `be9264d`。保留工作区已有的训练、中文课程、评测和实验改动。
[示例准备脚本](../../scripts/prepare_formal_data.py)的 MID 知识分支只读取 KDConv 电影、音乐、旅游。
[旧课程](../../data/zh_skills/build.py)中对应生活讲解模板按场景分为训练 4 组、验证 1 组、测试 1 组。
[A800 记录](../../实验报告/训练性能与显存/d32_a800_disk_rehearsal.md)的 25 步 BPB 改善来自独立复算，原 2K 窗口有一题超长，完整 0/21 来自 4K 外推。该记录仍将正式训练列为 BLOCKED。

重点风险为跨集污染、错误监督、报告版本混用、评测泄题和重复发布。回归用例见
[数据及原生接口](../../tests/test_knowledge_zh.py)和[盲评兼容性](../../tests/test_knowledge_review.py)。
本次仅开发，未完成静态检查，未运行测试、训练、生成、恢复或性能对照。
未改数值计算、优化器、CUDA 流、注意力、KV 缓存、分布式通信及检查点格式。
真实参数更新、吞吐、显存、模型能力和正式训练条件均未验收。
