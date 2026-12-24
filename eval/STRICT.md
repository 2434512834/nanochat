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

为每个候选准备一份外部评测报告 reports/dev/<checkpoint_id>.json。真实标准套件、授权数据、盲评和隔离执行环境需要单独提供。程序校验报告，不代替官方执行器。每个候选必须覆盖全部 22 项。协议名、最小样本数和各项上下限见 strict_policy.json。所有候选必须使用相同的数据、样本列表和协议。小型套件需提前安排独立题源，例如按年份拆分 AIME，建议避免把同一套题同时计入开发与最终测试。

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

样本指纹用 nanochat.training_routes.admission.prompt_key(text).hex() 生成，输入为不带答案和模板的原题文本。文档用正文，多轮用稳定的原始任务描述。所有分区必须使用一致的规范。程序拒绝单项报告内部重复，也拒绝训练清单、训练期探针与开发集或终测集重合，同时禁止开发题出现在终测的任何指标中。同一分区内的不同指标可以共用语料，例如语言损失和 BPB。精确指纹无法发现未列入清单的来源或语义改写。独立评测方仍应管理权限，核实清单完整性并做题族、近重复和语义污染审计。

开发阶段逐项检查绝对下限和历史最佳退化，任一项失败即淘汰。仅在合格候选中按等权均分选优，Loss 和 BPB 转为 1/(1+值)，同分取较早候选。结果写入 development.json 和 selection.json。另存 selection_exclusions.json，记录训练期探针与开发样本指纹的并集，其摘要由 selection.json 绑定。终测前须保留这三份文件与训练清单。旧版冻结文件若缺该摘要，将拒绝新终测，需在独立目录用原始清单和原始开发报告重新核验并锁定，不得改写历史决策。锁定后禁止在该目录继续训练或再次选模。

## 3 最终保留测试

仅在 selection.json 生成后，向独立评测方提供其中的 selected 和 selection_id。最终评测环境只加载获选模型。使用相同的指标协议和全新保留数据，报告顶层将 split 改成 final，并添加 selection_id。

```bash
.venv/bin/python -m eval.strict outputs/strict-cycle final reports/holdout.json
```

最终命令校验模型身份、开发集决策、训练清单完整性和样本量，写入 final.json。即使得分为零，也不会换模型、回滚训练、调整权重或重新选优。每个运行目录只接受一份有效的最终报告。报告包含每项分值与样本数，无晋级判定。训练端不应获得保留数据访问权限。文件锁限于当前运行目录，无法限制外部执行器另开实验或重复查询。

## 分项开发报告收集

各评测器可分别写入 parts/<checkpoint_id>/<指标名>.json，使用上文 dev 报告格式，
results 仅包含对应指标。先生成训练清单，再运行以下命令。

```bash
python -m eval.collect_dev outputs/strict-cycle parts reports/dev
```

缺少项目时输出候选检查点的缺项清单并以状态码 2 退出。齐备后验证样本数、协议、检查点及训练清单格式，
生成供 eval.strict select 使用的独立开发报告。此命令不启动外部评测器，不接收 final 报告。

## 直接运行 22 项评测

在独立评测环境中运行 `eval.strict_run`。它使用上面的训练清单与候选记录。13 项由本地模型测量，另外 9 项需提供专用评测器的逐题判定。这里的得分遵循项目协议，不能作为原基准排行榜认证。请在运行前确认题源、授权、划分、答案及评分方式。不得将训练探针或开发集改名当作最终测试。

### 题集目录

每个分区单独建目录。除两个共用 language.jsonl 的指标外，每项使用指标名加 .jsonl，每行一个 JSON 对象。按 strict_policy.json 的 min_samples 准备独立题目，使用原始题干做指纹，不拼接模板或答案。

| 指标 | 输入字段与计分方式 |
|---|---|
| validation_loss、bpb | language.jsonl 每行一个 text。窗口 2048，按 token 和 UTF-8 字节分别汇总 |
| ceval、cmmlu、mmlu_pro、gpqa_diamond | question、options 字符串数组、answer 大写选项字母。使用 eval.prepare 转换，最多生成 8 个 token |
| gsm8k、aime | question 或 problem、answer。取最后数值 |
| math | problem、answer 最终表达式。使用项目数学验证器 |
| bbh、fact_qa、unanswerable、ruler | question 和单个标准 answer，规范化精确匹配。RULER 使用包含上下文的单答案检索题。拒答任务须预先约定固定回复 |
| humaneval、mbpp、livecodebench、swe_bench_verified、ifeval、longbench、bfcl、terminal_bench、zh_multiturn | 每行 prompt 为稳定原始任务描述。外部执行器另交逐题评分，代码和终端任务应在隔离环境运行，中文多轮按整段盲评 |

非选择生成题最多生成 512 个 token，温度为 0。使用完整上下文，超出模型容量会报错。精确匹配不能判定开放问答的语义等价。

### 外部逐题结果

在分区目录的 `<checkpoint_id>/<指标名>.json` 保存以下形式的记录。dataset_sha256 为该项 JSONL 的文件摘要。scores 的键是 prompt_key(prompt).hex()，逐题填 0 或 1，只有 longbench 可用 0 至 1 的连续值。开发阶段省略 selection_id，最终阶段必须填入锁定值。校验绑定和覆盖率不能代替对外部执行过程的审计。

```json
{
  "split": "final",
  "checkpoint_id": "<selected checkpoint_id>",
  "selection_id": "<selection_id>",
  "metric": "humaneval",
  "protocol": "humaneval-pass-at-1-v1",
  "dataset_sha256": "<sha256>",
  "scores": {"<prompt hash>": 1, "<another prompt hash>": 0}
}
```

### 执行顺序

```bash
root=outputs/strict-cycle
python -m eval.strict_run pin dev suites/dev
python -m eval.strict_run check dev suites/dev "$root"
python -m eval.strict_run run dev suites/dev "$root" reports/dev --device cuda
python -m eval.strict "$root" select reports/dev "$root/training.sha256"

# 锁定后由独立评测方提供保留题和获选模型的外部逐题判定
python -m eval.strict_run pin final suites/final
python -m eval.strict_run check final suites/final "$root"
python -m eval.strict_run run final suites/final "$root" reports/held --device cuda
```

pin 创建 manifest.json，不覆盖已有清单。check 检查数据、模型和外部判定，不运行推理。run 要求新的输出目录。开发阶段写出每个候选的 JSON、逐题详情和 scores.md。最终阶段自动调用 strict.final，仅持久化汇总表、语言统计和运行目录下的 final.json，无需再次提交。最终评测应在受控目录中执行并限制日志访问。
