# 从分词器到模型筛选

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
