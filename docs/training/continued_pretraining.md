# MID 继续预训练

MID 从 BASE 或 MID Checkpoint 继承 GPT 和 Tokenizer，使用下一个 token 预测目标更新主干。训练预算由 `--num-iterations` 指定。默认沿用父模型的上下文长度。`--run dummy` 禁用在线实验跟踪。

## 语料与配比

先准备含 `text` 列的本地 Parquet 训练语料，保留 `shard_06542.parquet` 给训练期间的验证，并为该目录生成 P0 语料审计报告。训练和验证仍沿用 MID 的原有分割方式。正式配比要求提供 `--data-audit-report`。

复制 [配比示例](../../configs/continued_pretraining/mid_mix.example.json) 并替换分片名称。配置仅能引用审计训练集合内的分片，每个分片只能归属一个组。单列领域分片用于 DAPT，同时列出通用和领域分片用于 CPT-Mix。权重 `2` 表示每个列出的分片在确定性采样计划中重复两次。各组总分片数、分片行数、文档长度和 packing 都会影响 token 占比。

```powershell
python -m scripts.mid.mid_train --attention-backend sdpa --source base --model-tag base-tag --model-step 1000 --output-model-tag cpt-mix-001 --data-dir D:/corpora/mid --data-audit-report D:/reports/mid-audit.json --data-mix-config configs/continued_pretraining/mid_mix.example.json --num-iterations 1000 --run dummy
```

恢复同一阶段时使用 `--resume --source mid --model-tag cpt-mix-001 --load-optimizer 1`，以最新可恢复 Checkpoint 及原有数据、配比和训练计划继续。需要修改配比时，以旧阶段的 MID Checkpoint 启动新训练，指定新的 `--output-model-tag`，为该阶段单独声明预算。配比指纹、配比内容及权重语义随 Checkpoint 保存。

## 独立 BPB 评测

为通用中文、目标领域和未见领域分别预置独立的测试语料目录。每个目录将测试文本存为 `shard_06542.parquet`。提前按样本来源分组切分，排除训练、训练期间验证及这些样本的派生文本。

```powershell
python -m tasks.base.base_eval --source mid --model-tag cpt-mix-001 --step 1000 --eval bpb --data-dir D:/corpora/test-domain --heldout-bpb-label domain --device-batch-size 1 --split-tokens 32768 --output D:/reports/cpt-mix-001-domain.json
```

对父模型、通用训练基线和纯领域分支使用相同语料标签、数据指纹、预算、模型上下文长度与评测设置。报告记录 `heldout_bpb`、测试分片指纹、输入 token 槽位及 Checkpoint 身份。BPB 越低越好。问答和数学逻辑仍需冻结对应任务及指标，可复用现有 CORE 和聊天评测入口。

当前配比以训练阶段为单位切换。阶段内动态权重、实际消耗的分来源 token 占比、跨数据集自动去重门禁，以及训练收益和旧 Checkpoint 的运行验收仍待补齐。
