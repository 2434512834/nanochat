# 三组指令训练对照

在 WSL 的仓库根目录运行。A 只训练直接回答，B 对理解和执行各赋 50% 权重，C 对直接回答、理解、执行分别赋 50%、25%、25%。所有组从 `initial/` 中同一个已绑定分词器的 checkpoint 独立开始，使用 FP32、SDPA、AdamW 和固定学习率。默认从零初始化一个小模型。若要从已有模型开始，在准备阶段传入 `--parent 目录 --parent-step 步数`，父模型须支持原生 dense MHA/GQA 和 v2 分词器。

## 语料

准备一个目录，其中有 `train.jsonl`、`dev.jsonl`，以及 `blind/` 下的 `new_content.jsonl`、`new_form.jsonl`、`both_new.jsonl`、`distractor.jsonl`、`long.jsonl`。每行是一条完整人工标注。

```jsonl
{"input":"请把ABC复制给我","understanding":"复制ABC","answer":"ABC"}
```

可额外提供字符串 `template_id` 和 `content_id`，作为划分校验的依据。问法相同的模板需使用相同标识。程序冻结文件原始字节、记录数和 SHA256，核对同任务矛盾目标及跨集合重叠。新问法组允许使用已见内容和执行输入。没有模板标识时，只能自动校验文本及标准理解的重叠。两条 ABC 回归演示应留在训练或开发示例中。

## 一键训练与评测

也可直接读取 Excel 工作簿。三张数据表名需为 `训练集`、`验证集`、`测试集`，可带下划线后缀。表头依次为「输入」「理解」「输出」。可另有说明页。输出保留原始文本。测试集优先保留，验证集其次，输入、理解或答案跨表重复时排除低优先级行。原工作簿保持原样，排除行号写入 `manifest.json`。

```bash
uv pip install --python .venv/bin/python openpyxl jieba==0.42.1
.venv/bin/python -m experiments.instruction_comparison all outputs/copy_xlsx \
  --xlsx /path/to/copy.xlsx --jieba --context 192 --steps 1000 --micro-batch 6 --accum 2 \
  --save-every 250 --understanding-budget 96 --answer-budget 96 --repeats 1
```

`--jieba` 也适用于 `scripts.tok_train`，启用后先分词再应用仓库正则及 BPE。分词行为随快照保存，重载此类快照的环境需要相同的 Jieba 版本。新词表默认上限仍为 32768，含特殊 token。共享初始模型与三组模型使用实际词表大小。理解和执行分别通过 `<|understand|>` 和 `<|execute|>` 标记，模型输入使用独立 ID。

要按字符训练，在 `scripts.tok_train` 或对照实验的 `prepare`、`all` 中使用 `--character`。该选项与 `--jieba` 互斥。从训练数据按频次选取非 ASCII 字符，频次相同时按 Unicode 码点排序。每个已收录字符占一个 token，未收录字符逐 UTF-8 字节编码。例如 `ABC` 和 `ACB` 分别为 `[65, 66, 67]` 和 `[65, 67, 66]`。字符级词表需要单独初始化 BASE。用新 BASE 启动对照时，仅传 `--parent` 和 `--parent-step` 继承其词表。

```bash
.venv/bin/python -m scripts.tok_train --dataset-path outputs/copy_xlsx/base_data \
  --output-dir outputs/copy_char/tokenizer --character --instruction-tokens
```

从工作簿开始预训练时，可先运行 `convert-xlsx 输出目录 --xlsx 语料.xlsx`。它导出全部行和 BASE 使用的训练、验证 Parquet。随后用 `scripts.tok_train --dataset-path 输出目录/base_data --jieba --instruction-tokens` 生成 BASE 分词器。要保留原始划分并跳过 BASE 文本扫描，给 `scripts.base_train` 传入 `--no-reject-cross-split-duplicates`。文件哈希仍写入 checkpoint，续训时沿用同一开关。用 BASE checkpoint 启动比较时，加 `--parent BASE目录 --parent-step 步数 --xlsx 语料.xlsx --keep-workbook-rows`。这一选项保留原表中的重复行，报告按原表计分。

GPU 评测可加 `--prefill-chunk-size 32 --ins-sampler cuda-graph`。两阶段的 CUDA Graph 覆盖采样器，单请求延迟按逐条生成计时。

```bash
export NANOCHAT_OFFLINE=1
.venv/bin/python -m experiments.instruction_comparison all outputs/my_abc_run \
  --data-dir /path/to/corpus --steps 500 --context 192 --micro-batch 3 --accum 2 \
  --save-every 50 --understanding-budget 32 --answer-budget 32 --repeats 3
```

使用新输出目录。上面的步数是命令示例。单机多卡加 `--nproc 2`，保持全局容量一致时，应相应调整每卡微批或累积次数。小规模冒烟验证可改用 `--data-dir data/zh_skills/isn_example --smoke --steps 4`。此时只读取训练集和开发集。

## 单组与续训

```bash
py=.venv/bin/python
$py -m experiments.instruction_comparison prepare outputs/my_split_run \
  --data-dir /path/to/corpus --context 192
$py -m scripts.chat_sft instruction-comparison outputs/my_split_run \
  --arm C --steps 500 --micro-batch 3 --accum 2 --save-every 50 --stop-after 100
$py -m scripts.chat_sft instruction-comparison outputs/my_split_run \
  --arm C --steps 500 --micro-batch 3 --accum 2 --save-every 50 --resume
```

同一根目录中的 A、B 各按相同训练设置运行后，可执行 `$py -m experiments.instruction_comparison evaluate outputs/my_split_run --steps 500`。已有报告可用 `--output 新目录` 另行评测。普通 `scripts.chat_sft` 的训练和续训命令保持原语义。单组实验可用 `--weights` 显式配置三个系数；活跃任务应与组别一致。新模式不叠加原 SFT 的区域权重。

每个微批行只容纳一条独立会话，任务标签对齐右移后的助手正文和结束符。每次更新先统计全卡、全累积窗口中各任务的有效 token 数，再按各自分母归一化 CE。固定每步的输入容量为「卡数 × 每卡微批行数 × 累积次数 × 上下文长度」。每次抽完整的原始记录并展开全部活跃任务，剩余行补空。各组实际覆盖的原始记录数可能不同，报告会单列。尾部原始记录跨更新保留，下一轮重新打乱。

## 输出

- `manifest.json` 记录数据与初始化身份。各组目录保存模型、优化器、调度器、随机状态和采样位置。
- `evaluation/报告.md` 和 `summary.csv` 分组比较 A 直接、B 两阶段、C 直接、C 两阶段，列出准确率差值和延迟差值。C 的两个结果使用相同权重。
- `predictions.jsonl` 保留逐题预测、失败原因、标准理解执行诊断与独立计时。GPU 下两阶段路径直接传递实际生成 ID，CPU 使用显式参考路径。准确率按原文精确匹配，失败计入分母。
- `training.jsonl` 和 `training_summary.json` 记录每次更新的任务损失、样本/有效 token 数、重复执行输入曝光和原始记录覆盖。单种子结果只能描述本次语料和训练预算。
