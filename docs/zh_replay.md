# 中文 SFT 回放与遗忘对照

在同一个父模型上训练四个独立的有限 SFT 轮次，通用监督分别占 0%、5%、10%、20%。取样单位为完整会话。相同 `group_id` 的会话一起入选，装箱顺序仍由原生配方决定。按分词后的有效监督位置计费，包含助手结束符，排除用户输入、工具观察和填充。四组使用相同的开发集。监督量相同并不保证序列数、训练步数或输入 Token 数相同。

## 冻结独立实验

准备两份独立发布的中文课程，专项和通用对话各一份。也可给任一输入显式加 `--specialist-kind jsonl` 或 `--general-kind jsonl`，目录中放已审核的 `train.jsonl`、`dev.jsonl`，每行含原生 `messages`。可带 `task`、`sample_id` 和 `group_id`。不要用该入口绕过 Agent 专用审核。脚本只读取训练和开发分区，封存集与外部数据的近重复审计仍需单独执行。

以下为 WSL Linux 命令示例，本轮未执行。使用与父模型相同的分词器和一个新目录。

~~~bash
python -m scripts.zh_replay freeze --specialist "$SPEC" --general "$GENERAL" \
  --tokenizer-dir "$TOKENIZER" --max-seq-len 2048 --supervised-tokens 20000 \
  --seed 42 --output "$OUT/replay"
~~~

总预算必须为 20 的正整数倍。若完整组不能恰好组成每档预算、来源重复、分区泄漏、样本过长或源文件变动，则整次发布失败。程序在临时目录生成四份 SFT 视图和原生配方后统一发布。每份视图实际包含选中的会话文本，应按原数据的访问权限保存。根清单记录源文件摘要、种子、上下文、各档样本数及监督量。配方绑定最终绝对路径和视图字节，移动目录后需重新冻结。大预算且组长度差异较大时，精确选组需要额外的内存。

分别按[原生 SFT 说明](zh_training.md)启动四次训练，固定父检查点、分词器、硬件、优化器、种子和批量。每次采用不同输出标签。对 `PCT` 依次使用 `0`、`5`、`10`、`20`，训练参数加入 `--sft-sampling-recipe "$OUT/replay/replay-$PCT/recipe.json" --num-iterations=-1 --max-seq-len=2048 --chatcore-every=-1`。不要再指定其他数据源。对照中途恢复要使用原配方。

## 同题检测

用 `scripts.zh_eval` 分别为父、子检查点生成通用对话和专项两对报告。每对使用相同题集、模式、历史策略和种子。通用与专项可以从同一题集选取不相交的任务。保持率需要闭式判分题，开放题另做盲评。

~~~bash
python -m scripts.zh_replay compare \
  --recipe "$OUT/replay/replay-$PCT/recipe.json" --checkpoint-dir "$CHILD" \
  --general "$BASE/common.json" "$AFTER/common.json" \
  --specialist "$BASE/specialist.json" "$AFTER/specialist.json" \
  --output "$OUT/compare-$PCT.json"
~~~

程序按专项新报告中的步号读取子检查点，核对原生配方、实际提交量、父子身份及两对报告协议。每次输出一档结果。横向对照时核对父模型、监督总量、各自的 `protocol_sha256` 与父模型报告摘要相同。保持率分母为父模型原本答对的轮次。原本没有正确轮次时标为 `NOT VERIFIED`。同时查看 `regressed_ids`、`recovered_ids`、`accuracy_delta` 和未判分数，可发现准确率不变但原来答对的题变错的情况。该流程不会自动选优或发布模型。

## 审计范围

起点为本地 main 的 `be9264d`。开发期间其他流程将 HEAD 推进至 `5669ed5`，已复查相关接口。本次新增 `scripts/zh_replay.py`、`tests/test_zh_replay.py` 和本文。原有混合采样按比例与上限分配，无法单独保证四组有效监督量完全一致。本入口调用完整渲染、SplitGuard、local_recipe.build，训练沿用 chat_sft 和 local_recipe.replay，比较复用 sft_cycle.complete 与 zh_scoring.compare_reports。重点防范分区泄漏、预算偏差、部分发布及评测错配，不改变模型、分词器、训练核心、优化器、恢复逻辑或 CUDA 实现。

按最新要求已停止静态检查，未执行 Python。待在 WSL 运行 `python -m pytest -q tests/test_zh_replay.py tests/test_zh_publish.py tests/test_zh_eval.py` 并验收上述 CLI、真实训练与断点重放。实际监督量、Loss、梯度、参数更新、优化器状态、RNG、GPU 和分布式行为、性能及模型能力均未验证。
