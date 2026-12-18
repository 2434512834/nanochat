# 中文多步任务训练与评测

这个流程用结构化事实和有依赖的步骤生成训练样本，用现有的 Base、SFT、checkpoint 和 Engine 训练与解码。首版为 Dense GQA + SwiGLU，默认词表大小为 32,768（含特殊 token），可在实验 YAML 中通过 `vocab_size` 指定其他值。旧语料或 checkpoint 无需迁移。以下示例用独立目录训练新模型。

| 目录 | 职责 |
| --- | --- |
| `data/reasoning_corpus.py` | 生成问题、分组切分、编译训练消息、导入 LCCC，分别发布开发包和封存测试包 |
| `nanochat/reasoning/` | 共享的分区与输出协议、确定性的独立求解和评分 |
| `nanochat/chat_protocol.py`、`nanochat/supervised_loss.py` | 聊天模板编码、监督区域及整更新窗口的加权目标 |
| `scripts/chat_sft.py`、`scripts/chat_sft_core.py`、`scripts/sft_admission.py` | 加载、准备缓存、拼接、续训和分区统计 |
| `scripts/reasoning_run.py`、`scripts/reasoning_eval.py` | 双实验编排、封存测试和逐题生成报告 |

## 离线小规模验收

使用已转换的 LCCC-Base Parquet 目录。该目录应有 `train/` 和 `val/`，如需导入对话还应保留 `turns` 列。开发语料和封存测试分别存放，SFT 入口只读取开发包。Tokenizer 只读取预训练的 `train` 分片。运行器比较 held-out 原始题面与预训练 `train` 全文的规范化确切匹配，生成器另外检查合成任务的题组、模板及操作组合隔离。外部语料的改写泄漏需要独立审查。

```bash
export PYTHON=/path/to/venv/bin/python
export LCCC=/path/to/parquet/lccc_base
export RUN_PARENT=/path/to/artifacts/reasoning-smoke

"$PYTHON" -m data.reasoning_corpus \
  --output-dir "$RUN_PARENT/corpus-development" \
  --sealed-test-dir "$RUN_PARENT/corpus-sealed" \
  --train-count 64 --dev-count 12 --test-count 12 --seed 42 \
  --lccc-dir "$LCCC"

"$PYTHON" -m scripts.reasoning_run train \
  --run-dir "$RUN_PARENT/experiment" --config runs/reasoning_smoke.yaml \
  --pretrain-data "$LCCC" --corpus-dir "$RUN_PARENT/corpus-development"

"$PYTHON" -m scripts.reasoning_run test \
  --run-dir "$RUN_PARENT/experiment" --sealed-corpus "$RUN_PARENT/corpus-sealed"
```

运行器训练一次 tokenizer 和 Base。在独立的 SFT 目录复用相同 Base、相同 tokenizer 和分区 token cache。各组采用相同总步数、样本顺序和初始优化器策略，并核对 checkpoint 的样本曝光和最终 packer 游标。`selection.json` 只用 dev 的完整成功率选择，平局保留先运行的均匀 CE，其中还包含按题组配对的差值区间。`test` 固定 baseline 和已选配置的 checkpoint 身份再生成，输出逐题报告和总表。运行器逐个检查进入后续阶段的 checkpoint 权重与优化器状态是否有限。这个检查不能代替每一步的优化器数值保护。

正式 pilot 可使用 `runs/reasoning_pilot.yaml` 和 3,000/300/600 的发布规模。该配置将答案权重 2 和 4 分别与均匀 CE 对照。验收用 `reasoning_smoke.yaml` 显式使用 13,000 词表，适配小规模 tokenizer 语料。运行器在 Base 开始前核对实际词表大小。短训练的自由生成准确率不代表模型能力。

## 独立训练、断点与评测

可直接调用现有 SFT 入口，给 `NANOCHAT_BASE_DIR` 指定自己的实验目录。其 `tokenizer/` 和 `base_checkpoints/` 需要提供同一个初始 Base。`--reasoning-corpus` 与其他 SFT 数据入口互斥。均匀 CE 用 `--loss-mode uniform`，加权 CE 用 `--loss-mode token_weighted --answer-loss-weight 2`。`--region-loss-weight REGION=VALUE` 可多次传入其他区域。监督区权重严格为正，`ignore` 固定为 0。权重和值域、数据、tokenizer、协议和需要复现的设置均绑定到续训。续训重新传入同一训练设定，去掉 `--model-step`，改用 `--resume-step 已保存步数`。改变目标或配方需另开实验。

```bash
export NANOCHAT_BASE_DIR="$RUN_PARENT/experiment/weighted-1"
"$PYTHON" -m scripts.reasoning_eval --corpus-dir "$RUN_PARENT/corpus-development" \
  --split dev --source sft --model-tag reasoning --step 2 \
  --tools off --max-new-tokens 256 --output "$RUN_PARENT/weighted-dev-repeat.json"
```

评测使用模型自由生成。分步模式强制验证可解析的操作、事实引用和步骤依赖；不能验证的自然语言保留为 `unverifiable`，计入过程题分母。直接模式给出答案正文，聊天模式使用普通正文。报告分开记录答案准确率、完整成功率、过程可验证覆盖率、过程成功率、截断和每题 token。选择权重时查看同一批 dev 题和相同解码设置的结果，报告各切片独立题组数量。普通对话的保留能力需要结合普通对话专项评测；自由聊天不适合只用参考文字精确匹配评分。

封存包包含一组两轮追问。默认 `--history self` 回放模型第一轮实际生成的 token，`--history gold` 则使用完整参考历史作诊断。两种历史模式分别生成报告，封存对照使用 `self`。

题目的可信事实和求解目标来自 corpus，模型只看到题面和输出模式提示。分步回复中的推导每行是一条 JSON 操作，验证器解析事实与前序步骤的引用并重算结果。以下是金额题的推导行示例。

```text
【推导】
{"id":"s1","op":"add","inputs":["fact:first_quantity","fact:second_quantity"],"result":20}
{"id":"s2","op":"mul","inputs":["step:s1","fact:unit_price"],"result":60}
{"id":"s3","op":"sub","inputs":["step:s2","fact:discount"],"result":50}
【答案】
50元
```

开发包和封存包的 `manifest.json` 仅共享版本和各 split 的 SHA-256 承诺。训练保存开发包摘要，封存验收校验 publication identity，再载入 test 本身。修改其中任意 split 的字节需发布新的数据版本，并用该版本重新比较。

推理示例使用 `scripts.chat_cli --answer-mode steps|direct|chat`。`--show-reasoning 0` 隐藏显示，生成和历史仍保留原始 token。`--max-steps` 是结构化输出验收上限，`--max-new-tokens` 控制生成预算。训练的过程说明是模型生成的可核验文字。实际工具开启和关闭应分别报告；当前推理验收默认关闭工具。

## 云端验收记录

源码位于云端 `/hy-tmp/nanochat-reasoning-20261215/v5`。默认 CPU 验收 1,034 项通过、88 项跳过。RTX 5060 Ti 用 LCCC-Base 样本训练 13,000 词表和 3 步 Base，再分别运行 2 步均匀、加权 SFT。64 条训练、12 条 dev 和 12 条封存 test 组成短程验收语料。SFT 两组的曝光摘要一致，加权臂从第 1 步恢复后的模型张量、优化器状态及 packer 游标与连续运行逐项一致。

封存包中的追问分别用 `self` 和 `gold` 历史运行，第二轮的输入 token 哈希不同。短程模型在 dev 的完整成功率为 0，按平局规则选中均匀 CE；封存评分和推理 CLI 均保留格式失败等状态。另验证了 3,000/300/600 的 pilot 数据包发布，未执行 pilot 训练。

[逐题评分、区域统计和云端验收日志](reasoning_smoke_evidence.zip)

## CLI 整数答案校验

```sh
python -m scripts.chat_cli --model-tag MODEL --answer-mode direct --verify-arithmetic --prompt "请计算 12 + 30？" --max-new-tokens 128 --json
```

该开关校验完整表达式里的两个整数和一个运算符，支持加减乘及整除。也支持项目算术语料的中文题式，并要求文字和括号里的算式一致。任意长文本、复合算式和非整数商沿用普通生成路径。

首个结果通过时直接返回。只有完整的整数答案与算式结果冲突时，才使用剩余生成预算尝试修正一次。修正提示只有校验失败反馈，最终答案由模型生成。没有通过校验时，CLI 标记失败，单次请求模式返回非零状态。JSON 中的 `arithmetic_verification` 记录验证状态、尝试次数以及累计生成 token 数量。格式不确定、剩余预算不足或修正提示无法放进上下文时结束当前请求。
