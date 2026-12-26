# 中文后训练的条件蒸馏

以下选项都加到 `scripts.distill_train`，编排时沿用 `mode="distill"`。保持学生分词器、模型结构和默认训练行为。新选项会写入 `stage_training.settings`，训练目标仍归类为 `logits_kd`。本次只做开发和静态检查，没有运行训练或测试。

## 纠错和示范

以下是 SDPO 训练集的一行。验证集使用独立问题和独立反馈。

```json
{"prompt":"精简这句话。奶奶最爱吃自家院子里种的甜葡萄。","failed_response":"我喜欢吃葡萄。","feedback":"主语应是奶奶，保留程度信息。","response":"奶奶最爱吃葡萄。","teacher":"人工复核"}
```

```bash
python -m scripts.distill_train --source-dir checkpoints/sft --source-step 100 \
  --train data/corrections.train.jsonl --validation data/corrections.dev.jsonl \
  --output-dir checkpoints/sdpo --steps 100 --self-distill sdpo \
  --online-max-tokens 64 --online-attempts 6 --data-guard reject
```

- [SDPO](https://arxiv.org/abs/2601.20802) 使用数据中已有的错误回答和反馈。在线新回复沿用同一问题的反馈，不会自动为新回复生成新的批评。
- [SDFT](https://arxiv.org/abs/2601.19897) 改用 `--self-distill sdft`。提供 `demonstration` 文本，缺省使用 `response`。两种方法都可以把 `prompt/response/teacher` 换成以文本答案结尾的 `messages`。
- 教师为阶段起点的冻结副本。教师独享附加提示，两侧仅对齐最后一轮回复及结束符。训练默认由学生在线生成，逐位置最小化反向 KL。原生采样要求单进程，超出上下文或多次未生成完整回复会报错。验证使用数据中的最终答案作为固定轨迹。蒸馏损失不能代替独立生成能力评估。
- 设置 `--on-policy-fraction 0` 可仅使用数据轨迹。设为 0 到 1 之间可混合采样。在线训练要求 `--soft-weight 1`，离线可指定更小的正值混入真实答案的交叉熵。显式切换 `--kd-loss forward` 可用正向 KL。

## 多教师 OPD

同分词器教师从 0 开始编号，主教师权重为 1。以下参数让数学任务只使用主教师，写作只使用附加教师，通用任务按 1 比 2 混合温度缩放后的概率。

```bash
--teacher-dir checkpoints/math --teacher-step 100 \
--extra-teacher checkpoints/writing 200 2 --on-policy-fraction 1 --soft-weight 1 \
--teacher-route math 0 --teacher-route writing 1 \
--teacher-route general 0 --teacher-route general 1
```

训练和验证均应在 JSONL 中标记 `"task"`。省略时取数据分组名，如 `train`、`validation` 或 `--task` 的名称。缺失映射直接报错。教师选择在候选生成和困难样本筛选期间保持一致。

## 跨分词器

在单教师参数后加 `--cross-tokenizer`。支持不同原生字节级 BPE 快照，要求两套分词器覆盖全部字节并具有相同聊天控制符集合。只接受离线文本对话和完整软监督。各自渲染历史和回复后，在双方拥有相同 UTF-8 字节前缀的位置对齐预测。将每个词表按下一字节聚合概率，控制符逐个保留，计算正向或反向 KL。训练归一化只计对齐位置，包括最后的结束边界。这是降维后的分布目标，同一首字节内各 token 的相对概率没有单独监督。

## 待验收

后续在 WSL 中运行 `tests/test_conditional_kd.py`、现有阶段和 OPD 回归，再检查真实入口的梯度、更新、续训、独立纠错与通用能力、显存和吞吐。跨分词器聚合在 GPU 使用并行加法，低位舍入差异及确定性需专项评估。
