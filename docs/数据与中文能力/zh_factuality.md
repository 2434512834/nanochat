# 中文单跳事实绑定与核验

用途是诊断模型能否随可见事实改变答案。合成题只支持相同任务内的比较。首答、采样重排、外部核验和检索要分别报告。每次使用全新的输出目录。以下示例在 WSL Linux 的仓库根目录执行，使用与本地检查点匹配的环境。

## 发布开发题并核对父模型

```bash
set -euo pipefail
export NANOCHAT_OFFLINE=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled
export PYTHONPATH="$PWD:/usr/lib/python3/dist-packages"
: "${CKPT:?需要父检查点目录}" "${STEP:?需要检查点步数}" "${OUT:?需要新目录}" "${DEVICE:?需要设备类型}"
mkdir "$OUT"
python -m scripts.zh_fact_data data --data "$OUT/single" --seed 123042 \
  --train-groups 128 --dev-groups 12 --test-groups 12 --ood-groups 12
python -m scripts.zh_fact_data freeze --data "$OUT/single" --checkpoint-dir "$CKPT" \
  --step "$STEP" --context 512 --output "$OUT/plans"
for mode in free rerank verified; do
  opts=()
  if [[ "$mode" != free ]]; then opts+=(--fixed-search-budget); fi
  python -m scripts.zh_eval --suite "$OUT/single/dev.jsonl" --tasks fact_binding \
    --checkpoint-dir "$CKPT" --step "$STEP" --device-type "$DEVICE" \
    --mode "$mode" --history self --seed 42 --max-new-tokens 16 \
    --candidates 3 --refinements 1 "${opts[@]}" --output "$OUT/$mode.json"
done
python -m experiments.zh_fact_compare --suite "$OUT/single/dev.jsonl" \
  --baseline "$OUT/rerank.json" --candidate "$OUT/verified.json" \
  --target-coverage 0.5 --output "$OUT/paired.json"
```

短答案上限 16 适用于本次词表。换检查点先复核最长参考回答连同结束符能否放下。`data --controls` 在新的发布目录对每组添加四项对照，真前提和错误前提的问法相同，同值重复与矛盾材料只变一个数，日期对照保持字频，另加无拒答提示的缺记录问法。训练视图保持不变。`data --evidence` 单独生成含 answer、evidence、confidence 的资料题，按其实际长度重新设定上限。单跳短答过关后再做证据训练。

发布按场景和实体池隔离，继承现有 SplitGuard 和近重复检查。主训练池是两个分支的并集。训练时只将 `plans/A.json` 或 `plans/B.json` 交给 `scripts.chat_sft --sft-sampling-recipe`。A 的第二条换独立主体，B 的第二条交换同一场景的事实。答案及其排列逐项匹配，源文档多样性仍不同。`freeze` 只读取两支的 train 和 dev，校验原生词表、监督掩码、EOS 和截断。样本重复次数通过 `--repeats` 显式设定，核对实际提交的监督 token 和优化器更新。

## 解释评测

- `factuality.first` 和 `factuality.final` 分别按原题单统计首答与最终输出。`cases` 用题目 ID 联结。必需问题或组员缺失会中止分析。四联题只取原题、交换、无关修改、删除记录。已有 reliability 与 reasoning 的 record 四联题也支持这项核算。
- 协议正确要求正常结束及指定格式。具体数字即使截断或格式错误，也进入可识别的事实断言核对。明确拒答、空输出、没有可用候选、核验拦截、未正常结束、格式错误和待盲审各有字段，部分可重叠。拒答后猜数字仍计断言。只解析受支持的数字回答，复杂表达保留 review_ids。未判定上下界描述未知分类带来的不确定性。没有已答题时报 null。
- `answerable_accuracy` 按所有可答题计严格正确，`answered_error` 核对实质答案的事实内容。引用支持要求答案与所需证据同时正确。confidence 的监督是材料可答性，禁止当作本次答案正确概率。历史 summary 的条件指标仍保留原口径。
- 同模式同协议换模型可用 `--compare-with`。跨模式通过 `experiments.zh_fact_compare` 核对题单、原候选与预算。搜索成功时不提前停止，但无草稿或上下文不足仍可少调用。修订反馈和选择策略可能不同。`cost` 记录包括丢弃候选的调用、生成和预填 token，墙钟时间包含逐题生成与打分。
- 只在 dev 使用候选一致度排序，以首轮公开提示的 SHA-256 平局裁决。自由生成仅能按该摘要抽取子集。工作点取向上取整的目标题数。无法达到时不报告风险差。配对区间按场景重采样，不能替代盲评或独立种子复测。

## 本地引用检索

已有 citation 题单须含 manifest，先设置 `CITATION` 为其目录。只用可见问题和本地材料，先取 top-k 再排序。直接组给出所有有效相关段落，检索组仅暴露实际命中的材料。两边按完整库判分。检索漏召、不可见引文、读错、格式错误、系统拦截和引用错误分开记录。

```bash
python -m eval.zh_retrieval prepare --suite "$CITATION/dev.jsonl" --output "$OUT/rag" --k 3
for view in direct retrieved; do
  digest=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["files"][sys.argv[2]+".jsonl"])' "$OUT/rag/manifest.json" "$view")
  python -m scripts.zh_eval --suite "$OUT/rag/$view.jsonl" --suite-sha256 "$digest" \
    --tasks citation --checkpoint-dir "$CKPT" --step "$STEP" --device-type "$DEVICE" \
    --mode free --history self --seed 42 --max-new-tokens 256 --output "$OUT/$view.json"
done
python -m eval.zh_retrieval compare --data "$OUT/rag" --direct "$OUT/direct.json" \
  --retrieved "$OUT/retrieved.json" --output "$OUT/rag_compare.json"
```

公开核验器只收可见题面和候选，支持有限中文登记语法与带日期的单项目引用语法。后者要求 state、answer、citations，冲突时保留全部有效相关引文。题面无法完整识别时返回 uncertain，不能据此证明资料不足。检索阶段已漏掉的证据无法靠题面核验补回。详见 [中文评测](zh_eval.md)。

## 本轮记录

[单跳短训实测与审计](../../outputs/factuality_01a2b232/REPORT.md) 和 [复现脚本](../../outputs/factuality_01a2b232/reproduce.sh) 位于本地输出目录。门槛、模型身份和结论仅适用于该轮。
