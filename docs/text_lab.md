# 通用文字实验指南

任务规划、纠错、写作、归纳、需求 Agent 和冻结主干控制见[文字能力短测指南](text_skills.md)。

完整候选评分、已完成首答的保留策略见[自回归候选选择](ar_candidates.md)。

在云端 Linux 仓库根目录激活训练环境。使用已有的分词器和数据目录，设置 `NANOCHAT_BASE_DIR`、`NANOCHAT_TRAIN_PYTHON="$PWD/.venv/bin/python"`。以下命令默认使用单卡，使用新的输出目录。实测结果和适用范围见[复验报告](text_lab_validation.md)。

## 先分开验证三个架构选项

[runs/text_lab.json](../runs/text_lab.json) 是小规模冒烟配方，使用 512 词表、8 层、宽度 256、GQA、SwiGLU、3 步。执行要求 `data/base` 有可用分片，词表与实际分词器匹配。扩大实验时先复制配方，在副本中设置真实词表、训练步数、多种子和评测间隔。

```bash
bash runs/A800.sh ablation runs/text_lab.json --output outputs/lab-grid --estimate
bash runs/A800.sh ablation runs/text_lab.json --output outputs/lab-grid --execute
bash runs/A800.sh ablation runs/text_lab.json --output outputs/lab-grid --resume-grid
```

可用 `--only initialization` 或 `--only attention_gate` 单独选择。每项相对同一基线只替换一组参数。恢复时保持筛选条件不变。

| 参数 | 作用 |
|---|---|
| `--depth-init legacy` | 保留默认初始化。scaled 在大于六层时按 6/层数缩小残差系数与 1 的偏差以及初始嵌入混合系数。identity 将两者设为 1 和 0 |
| `--attention-output-gate` | 对原生稠密 MHA/GQA 的多头结果施加逐元素 sigmoid 门，再做输出投影。与残差门独立，默认关闭 |

FFN 追加投影及循环计算仅保留在下方独立 binding 实验的 RefinedGPT 中。正式训练、模型预览和 SH 消融不再提供 `--ffn-refine-*`。普通检查点与显式关闭该功能的旧配置仍可用。启用过该功能的旧实验权重需要原实验版本恢复，不要手工删除元数据或关闭严格加载。新配方请使用新目录。

## 验证带证据的训练

```bash
python -m data.evidence_tasks outputs/zh-data
for seed in 42 137 2026; do
  for arm in plain target links; do
    bash runs/A800.sh evidence --data outputs/zh-data --output "outputs/zh-$seed-$arm" \
      --seed "$seed" --mode "$arm" --steps 480 --eval-every 80
  done
  bash runs/A800.sh evidence --data outputs/zh-data --output "outputs/zh-$seed-decay" \
    --seed "$seed" --mode links --decay cosine --steps 480 --eval-every 80
done
```

默认从头训练 3 层、宽度 96、上下文 192 的模型。也可从原生稠密文本检查点读取权重和分词器，使用新的 AdamW 优化器。需至少两层，关闭 dropout，使用单进程 SDPA。示例中的 `SOURCE` 和 `STEP` 指向相同来源的目录及已发布步数。

```bash
python -m data.evidence_records outputs/records --seed 91382 --train-groups 16000
for arm in plain links copy; do
  bash runs/A800.sh evidence --source-dir "$SOURCE" --source-step "$STEP" \
    --data outputs/records --output "outputs/records-$arm" --mode "$arm" \
    --seed 42 --batch-size 16 --lr 0.0001 --max-new-tokens 10 --steps 1200 --eval-every 200
done
```

- plain 只训练回答和结束符。target 在最后一层监督答案来源。links 再加入首层实体绑定。copy 要求标注的来源 token 与完整回答逐个相同，为每个预测位置监督一个对应的来源 token，排除结束符。无答案时省略来源标注。
- 辅助损失为目标区间注意力概率和的负对数，先按层内链接求均值，再对层求均值。默认 `--weight 0.5`，可选 `--decay cosine`。不把标注放进提示词。
- 首次运行加 `--stop-at 157`，续训时用相同命令换成 `--resume-step 157`。数据、分词器、来源、结构和训练配置需匹配。已完成的结果禁止覆盖。
- 每个目录的 `result.json` 记录开发曲线、选中步、测试单题和整组全对数。优先选开发集整组全对数，再比单题和更早步数。生成只输入前缀，验证回复含结束符。测试集参与格式、长度与泄漏检查，不参与更新和选步。

自定义数据需要 `train.jsonl`、`dev.jsonl`、`test.jsonl`。每行一个对象。以下例子以 Python 字符为单位，区间左闭右开。query 为 null 表示助手开始标记，整数表示提示词内的查询字符。

```json
{"group":"train-1","task":"lookup","prompt":"甲=7。问甲","answer":"7","links":[{"kind":"entity","start":0,"end":1,"query":2},{"kind":"entity","start":5,"end":6,"query":null},{"kind":"answer","start":2,"end":3,"query":null}]}
```

同组追问放在同一划分。分词后来源和查询重合、跨窗口、越界及跨划分重复会被拒绝。自行按人物、模板、文档划分，自动检查无法识别所有语义重复。

## 独立采集和评分

```bash
python experiments/text_lab/benchmark/bench.py make --out outputs/probe --seed 81345 --groups 100
python -m scripts.paired_eval collect --public outputs/probe/public --checkpoint "$SOURCE" \
  --step "$STEP" --output outputs/answers.jsonl
python -m scripts.paired_eval score --suite outputs/probe --answers outputs/answers.jsonl
```

采集进程只需 public 文件。评分进程核对协议、模型、题号及答案集。要求模型上下文能容纳问题和完整 256 token 输出预算。此处使用公开种子以便复现，正式比较应冻结模型后改用独立题目。外部模型需用同一协议实际采集，见[三模型评分说明](../experiments/text_lab/benchmark/README.md)。

## 复现附件符号实验

```bash
lab=experiments/text_lab/experiments
mkdir -p outputs/symbols
for probe in binding evidence transfer; do
  python "$lab/$probe.py" --out "outputs/symbols/$probe.jsonl"
done
python "$lab/summary.py" outputs/symbols > outputs/symbols/summary.csv
python "$lab/check_objective.py"
python "$lab/check_plans.py" > outputs/symbols/plans.csv
python "$lab/ladder.py" > outputs/symbols/ladder.csv
```

这些符号实验在云端 CPU 运行。配置预览和规模表只计算结构与参数，不启动大模型训练。
