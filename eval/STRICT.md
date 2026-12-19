# 正式训练的三组评测

在 WSL 项目根目录运行。此流程使用独立的 runs/strict_cycle.json 和 eval/strict_policy.json。各项阈值为本项目建议起点，无官方达标含义。先做开发集试验，确定版本、题集、采样、评分和硬件隔离协议，再开启正式训练。不能用最终测试成绩调整这些选项。

## 1 训练期检查

```bash
.venv/bin/python -m scripts.stage_pipeline runs/strict_cycle.json
```

先准备模板引用的训练数据。两个本地固定套件只作训练期探针，即使文件名中含 dev 也不得在正式开发集和最终测试中重复。中文基础准确率至少 60%，多轮逐题准确率至少 50%，各自相对历史最佳最多下降 2 个百分点。首个基座也要过门槛，该配置适合已有一定能力的训练任务。小规模冒烟测试仍可用原有示例。

训练期间允许根据训练验证集进行回放、奖励调节和阶段回退。严格模式禁止内嵌自我提升 test 和另一个能力矩阵。best.json 和 promoted.json 只代表训练期结果。训练结束后，training_candidates.json 记录所有获准进入开发评测的检查点、固定规则和训练探针指纹。

## 2 独立开发评测与锁定

```bash
root=outputs/strict-cycle
.venv/bin/python -m eval.strict "$root" inventory data/base data/dialogue
.venv/bin/python -m eval.strict "$root" select reports/dev "$root/training.sha256"
```

inventory 在训练完成后执行。按实际配置列出所有基座、对话及其他未自动登记的数据来源，支持 Parquet 目录、Parquet 文件和 JSONL。会流式生成每行一个小写 SHA-256 的清单。已有等价格式的清单也可以直接传给 select。常规后训练 JSONL、回放、自我提升和训练期探针在训练流程中自动登记。

为每个候选准备一份外部评测报告 reports/dev/<checkpoint_id>.json。真实标准套件、授权数据、盲评和隔离执行环境需要单独提供。程序校验报告，不代替官方执行器。每个候选必须覆盖全部 22 项。协议名、最小样本数和各项上下限见 strict_policy.json。所有候选必须使用相同的数据、样本列表和协议。小型套件需提前安排独立题源，例如按年份拆分 AIME，不能把同一套题同时计入开发与最终测试。

报告结构如下，示意中仅展示一个指标。实际须补全指标、真实哈希和样本数量。

```json
{
  "split": "dev",
  "checkpoint_id": "<id>",
  "results": {
    "ceval": {
      "protocol": "ceval-accuracy-v1",
      "dataset_sha256": "<该分区数据文件的 SHA-256>",
      "score": 0.72,
      "total": 300,
      "sample_hashes": ["<每个独立评分样本一个 SHA-256>"]
    }
  }
}
```

样本指纹用 nanochat.training_routes.admission.prompt_key(text).hex() 生成，输入为不带答案和模板的原题文本。文档用正文，多轮用稳定的原始任务描述。所有分区必须使用一致的规范。程序检查精确重复，无法识别改写、嵌入长文的片段或伪造报告。应由独立评测方管理数据和报告权限，并做题族、近重复和语义污染审计。

开发阶段逐项检查绝对下限和历史最佳退化，任一项失败即淘汰。仅在合格候选中按等权均分选优，Loss 和 BPB 转为 1/(1+值)，同分取较早候选。结果写入 development.json 和 selection.json。锁定后禁止在该目录继续训练或再次选模。

## 3 最终保留测试

仅在 selection.json 生成后，向独立评测方提供其中的 selected 和 selection_id。最终评测环境只加载获选模型。使用相同的指标协议和全新保留数据，报告顶层将 split 改成 final，并添加 selection_id。

```bash
.venv/bin/python -m eval.strict outputs/strict-cycle final reports/holdout.json
```

最终命令校验模型身份、开发集决策、训练清单、样本量和跨集合指纹，写入 final.json。即使得分为零，也不会换模型、回滚训练、调整权重或重新选优。每个运行目录只接受一份有效的最终报告。报告包含每项分值与样本数，无晋级判定。训练端不应获得保留数据访问权限。文件锁限于当前运行目录，无法限制外部执行器另开实验或重复查询。

## 分项开发报告收集

各评测器可分别写入 parts/<checkpoint_id>/<指标名>.json，使用上文 dev 报告格式，
results 仅包含对应指标。先生成训练清单，再运行以下命令。

```bash
python -m eval.collect_dev outputs/strict-cycle parts reports/dev
```

缺少项目时输出候选检查点的缺项清单并以状态码 2 退出。齐备后验证样本数、协议、检查点及训练集重叠，
生成供 eval.strict select 使用的独立开发报告。此命令不启动外部评测器，不接收 final 报告。
