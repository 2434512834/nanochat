# 从分词器到模型筛选

在固定训练流程前，可先用[模块化研究配方](research_modules.md)单独比较注意力、FFN、残差、位置编码、专家和优化器。推理搜索与服务调度可以继续使用同一份检查点。

在 WSL 的项目根目录运行。以下路径均相对于工作目录。复制 [v2 示例](../runs/training_cycle.example.json)，换成实际数据路径、训练步数、上下文长度、验证阈值和一个新的运行目录。示例按 CUDA 编写，包含 128K 实验，不能当成小显存预设。删除不需要的阶段即可。只使用已有模型进行后训练时，原来的 version 1 清单仍然可用。

```bash
cp runs/training_cycle.example.json runs/my_cycle.json
# 编辑 runs/my_cycle.json 后执行
.venv/bin/python -m scripts.stage_pipeline runs/my_cycle.json
```

## 预训练

新训练默认 Dense、NTP，MTP 和 FIM 都关闭。把下列选项放进 base.args，或追加到原有 scripts.base_train 命令。

| 选项 | 含义 |
| --- | --- |
| --mtp | 预测下一个 Token 之外，再预测一个未来位置 |
| --mtp-depth 2 --mtp-weight 0.1 | 加两个位置，两个辅助损失之和除以 2，再按 0.1 加权 |
| --no-mtp | 明确关闭，不能和正深度同时使用 |
| --fim-rate 0.1 | 对可放入上下文且可切分的完整文档按概率执行前缀、后缀、中间重排 |
| --model-type moe --experts 8 --expert-top-k 2 | 单独开启稀疏专家 |

MTP 复用最后一个 FFN、词嵌入和输出投影，训练时使用前一位置的真实标签，屏蔽跨 BOS 或忽略标签的目标。推理不额外生成 Token。断点续训继承深度和权重。基础预训练的 FIM 监督完整重排序列，CPT 的 FIM 只监督答案。验证数据不重排。

## 对照残差门和前馈层

`ampere.sh a800`、`ampere.sh a100`、`3090.sh`、`4060_full.sh` 共用单卡入口。`4060.sh ablation` 也转发到该入口。旧版 `4060.sh` 无参数时仍运行 LCCC 流程。各入口都保留原有训练规模。建议先查看参数量和预算。

```bash
bash runs/ampere.sh a800 ablation runs/gate_ablation.json --output outputs/gates --estimate
```

执行前准备 `data/base/{train,val}` 和 `NANOCHAT_BASE_DIR` 下的分词器。预估默认按 32768 词表计算，可在配方顶层填入实际 `vocab_size`。用 `--execute` 代替 `--estimate` 才会创建实验目录。中断后用相同配置和目录执行 `--resume-grid`。可以附加 `--chunk-steps N` 在未完成的试验内分段运行。

[配方](../runs/gate_ablation.json) 包含六组结构和三个种子，每次正式对照 1000 步。A 到 D 等预算，E 和 F 等预算。检查 `summary.json` 的 `matched_delta_bpb`，负值表示前一组验证 BPB 更低。E 减 F 比较额外参数用于残差门和加宽 SwiGLU 的差异。D 减 B 与 C 减 A 比较缩小前馈层、腾出同等参数加门的效果。训练与验证数据身份、分词器、实际监督量和预算不匹配时拒绝汇总。

只在需要诊断的 learned 变体内设置 `"residual-gate-probe-every": 100`。它会额外做一次短前向，在 BASE 的 `run_records/*/*/events.jsonl` 写入 `residual_gate_probe`。其中梯度范数来自本地裁剪前的整张门矩阵，更新量来自最多 4096 个权重，增益统计默认取 128 个位置。该选项默认关闭。

## 按阶段选择晋级指标

正式模板默认要求 BASE 的完整终评 BPB 严格低于同次运行第 0 步的 BPB（`val_bpb_change`、`lt`、0）。两次验证的数据指纹和计分字节数必须一致。第 0 步基线保存在 `validation_details.initial_validation`，可随检查点恢复。缺少基线的旧运行和 `--eval-final-only` 不能使用相对门槛。该门槛只能确认相对初始化有改善。索引器最低注意力覆盖率为 0.5，各段 MID 要求验证损失不增加，并保留回放门槛。SFT 起启用聊天门槛。

`--stage-promotion` 会整体替换模板中的规则。未指定规则的阶段沿用固定开发集准确率门槛。若已有相同数据与分词器的独立基线，可将下例保存为 `promotion.json`，或放在 v2 清单顶层的 `stage_promotion` 字段下。绝对 BPB 上限只演示格式。训练时沿用相同文件，变更门槛须另开目录。

```json
{
  "base": {"metric": "val_bpb", "op": "max", "value": 1.5},
  "indexer": {"metric": "attention_mass", "op": "min", "value": 0.5},
  "cpt": {"metric": "validation_loss_change", "op": "max", "value": 0}
}
```

```bash
bash runs/ampere.sh a800 --plan --stage-promotion promotion.json --no-teacher
```

上例显式省略可选的教师蒸馏。需要蒸馏时保留默认教师包或指定 `--qwen4-teacher PACK`。只填写计划中实际存在的阶段，RTX 的 GQA 计划应去掉 `indexer`。MID 展开为多段 `cpt`，每段各自检查验证损失的末值减初值。显式 `context` 阶段支持同一指标。

固定评测照常写入 `eval-*.json`，阶段决策写入 `decision-*.json`。采用阶段指标时，`chat_thresholds_passed` 仅用于观察，其分数不进入聊天阶段的历史最高分。缺失终评、空 BPB 分母、无效数值均会中止。原生阶段门槛、上下文检查、能力矩阵、SFT 及之后的准确率约束和独立最终评测仍生效。

## 会话与封闭题评分

正式 SFT 同时启用会话隔离和位置重置，训练与验证共享配置。独立的 `scripts.chat_sft` 保留原有命令行默认值。新对话协议 v3 将每条前置系统消息放在双重 user_start 和双重 user_end 控制标记之间，正文只按普通文本编码，系统段不参与监督。词表保持不变。带 v2 绑定的检查点按原模板推理，续训请用原版本代码。协议变化会影响含系统消息的输入长度和评测可比性。

`reward_conversation_v2` 用于封闭式记忆题，要求与完整参考答案一致，允许首尾空白及末尾单个中英文句号差异，同时检查记忆来源和矛盾项。`reward_fact_v2` 要求答案、来源和引文与审核过的参考 JSON 一致，并在对应原文中逐字核对引文。标注者需确认该引文确实支持答案。其他正确改写或其他引文也可能被拒，开放式任务应另作评估。

## 阶段约定

1. tokenizer 在 run_dir 下训练并检查编码往返，base 训练后按固定开发集打分。
2. cpt 做中期训练，可重复 context 阶段并递增 --extend-context-to。每个长度都需要实际长样本。
3. sft 从通过的 base 或 cpt 标签载入模型，重新初始化优化器。示例采用本地带 turns 列的对话 Parquet。
4. distill 接受带 prompt、response、teacher 的 JSONL。要使用本地教师生成并拒绝采样，移除 args 中的 --train，给该阶段增加下方 generate 字段。教师提示文件需要 prompt、answer、verifier，默认只生成一次且不筛选。自动生成的训练集在全局数据审计前准备。
5. rlvr 和 joint 走同一在线策略更新。joint 使用 --task 和 [调度文件](../runs/joint_schedule.example.json) 混合多个任务。每次更新如所有组奖励都相同则停止，避免没有训练信号的更新。
6. dpo 接受 prompt、chosen、rejected。所有原生后训练阶段要求 gates，沿用 version 1 的 validation 指标。用 optional 指定 distill、rlvr、joint、dpo 在未达阈值时跳过。配置错误、校验失败和训练异常仍会中止。

```json
{"generate":["--source","/models/teacher","--source-step","500","--prompts","data/prompts.jsonl","--reject-samples","8"]}
```

在 rlvr 或 joint 阶段可加入下列字段，用当前晋级模型训练奖励头。process 训练行含 prompt、completions 字符串数组和等长 labels 数组。outcome 使用 prompt、response、label。奖励头在达到验证阈值后才参与采样评分，评测只看验证器。

```json
{"reward":{"min_accuracy":0.65,"args":["--kind","process","--train","data/prm/train.jsonl","--validation","data/prm/val.jsonl"]}}
```

## 联合任务与并发

--verifier mixed 时每行给出 verifier。json 比较 JSON 结构并拒绝重复键。agent_steps 定义按顺序执行的动作和观察，动作错误时本轮失败，成功时将观察作为下一轮用户消息，只对模型生成的动作和最后回答计算策略梯度。观察来自数据文件，不执行外部命令。

```jsonl
{"prompt":"三加五等于多少？","answer":"8","verifier":"numeric_last"}
{"prompt":"仅返回 JSON，键为 x，值为 2","answer":"{\"x\":2}","verifier":"json"}
{"prompt":"先输出查库存，再按观察回答数量","agent_steps":[{"action":"查库存","observation":"库存是 6 件"}],"answer":"6","verifier":"numeric_last"}
```

--rollout-workers 控制组内线程数。--prefetch-groups 控制同时在途的组数，建议不超过 --accumulation-steps。默认单线程和零预取。原生后训练阶段的 processes 字段可设为 2 等正整数，使用单机 torchrun 数据并行。多进程中每个进程独立采样，每次更新前同步梯度。线程数会随组内并发和预取组数相乘。未实现跨版本的异步策略更新。

## 评测与恢复

evaluations 可放多套固定开发集及其 SHA-256。每套均须达到 min_accuracy，且相对上一晋级模型下降不得超过 max_drop。示例的中文小套件仅用于演示，应增补独立数学、代码、对话评测并另留最终测试集。原生阶段执行跨阶段数据审计，基础预训练、SFT 和奖励数据仍需单独检查与开发集的重叠。

- decision-N.json 保存阶段决定，eval-N-J.json 保存第 J 套开发集的结果。
- promoted.json 指向最近通过的阶段。回退通过选择父检查点完成，保留失败产物。
- best.json 在流程结束后指向各通过阶段末尾开发集准确率算术平均最高的模型，同分选最早者。不会遍历各阶段内部所有保存点。
- 同一清单重跑时复用已完成的训练并重新评估，从最近可恢复的步骤继续未完成的阶段。请保持输入文件不变，调整计划要换 run_dir。
