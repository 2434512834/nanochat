# 训练阶段审计与扩展

审计以当前工作区的训练入口、数据协议、检查点和评测代码为准。

| 阶段 | 当前实现 |
| --- | --- |
| CPT、领域适配 | BASE 已支持原任务恢复。新增 CPT 入口从已验证的 checkpoint 初始化，支持领域 JSONL、通用语料回放和独立的通用验证集。 |
| SFT | 已有 `chat_sft`、离线预检、监督区域与验证流程。新增 `--init-source` 接收 CPT、KD 和 DPO 的产物。 |
| 多任务、课程学习 | 原 SFT 有 `TaskMixture`、`TaskSequence` 和固定采样配方。新入口支持按更新步切换的加权任务采样。 |
| CoT、过程监督 | 已有 `reasoning_run`、结构化推理语料、区域加权和步骤验证。通用过程奖励模型尚缺。 |
| KD | 新增教师回答交叉熵和同 tokenizer 的在线 logits 蒸馏。 |
| DPO | 新增选择/拒绝数据、冻结参考模型和留出偏好评测。 |
| 工具调用 | 已有 GSM8K 计算器轨迹、聊天协议和执行器。多工具选择和失败恢复专项训练尚缺。 |
| 长上下文 | 已有模型长度配置、上下文策略和评测。长序列语料、RoPE 扩展与训练专项尚缺。 |
| Memory | 已有对话历史；持久化记忆写入、检索及专项训练尚缺。 |
| 对比学习、多模态、自我改进 | 未发现完整训练流程，按审计清单暂缓。 |

## 入口和数据格式

在仓库根目录运行。源目录直接指向包含 `meta_*.json` 的模型目录，且源步数显式指定。将输出放到下表对应的 `NANOCHAT_BASE_DIR` 子目录中，即可用模型族和标签加载。示例使用 `cache` 作为 `NANOCHAT_BASE_DIR` 的值。

| 入口 | 输出目录示例 | JSONL 每行示例 |
| --- | --- | --- |
| `scripts.cpt_train` | `cache/cpt_checkpoints/domain` | `{"text":"领域语料正文"}` |
| `scripts.distill_train` | `cache/distill_checkpoints/student` | `{"messages":[{"role":"user","content":"问题"},{"role":"assistant","content":"教师答案"}]}` |
| `scripts.chat_dpo` | `cache/chatdpo_checkpoints/preferred` | `{"prompt":"问题","chosen":"高质量回答","rejected":"低质量回答"}` |

DPO 的 `prompt` 也接受以 user 结尾的多轮消息数组，偏好分数只累计最后一轮回答及结束标记。KD 的教师回答由数据准备阶段提供。加上 `--teacher-dir PATH --teacher-step N` 启用在线 logits 蒸馏，需要 checkpoint 的 tokenizer 指纹完全一致。两种 KD 都只为助手目标计算损失。

```sh
python -m scripts.cpt_train --source-dir cache/base_checkpoints/base --source-step 1000 --output-dir cache/cpt_checkpoints/domain --train domain-train.jsonl --validation domain-val.jsonl --replay general-train.jsonl --replay-validation general-val.jsonl --steps 200
python -m scripts.chat_sft --init-source cpt --model-tag domain --model-step 200
python -m scripts.distill_train --source-dir cache/chatsft_checkpoints/domain --source-step 100 --output-dir cache/distill_checkpoints/student --train teacher-train.jsonl --validation teacher-val.jsonl --steps 100
python -m scripts.chat_dpo --source-dir cache/distill_checkpoints/student --source-step 100 --output-dir cache/chatdpo_checkpoints/preferred --train pairs-train.jsonl --validation pairs-val.jsonl --steps 100 --beta 0.1
```

CPT 验证结果分别记录领域损失与回放验证集损失，训练前后的结果都写入 checkpoint。默认按样本概率回放 20%，可用 `--replay-fraction` 修改。CPT 把单篇文章切成相邻训练片段，每个正文 token 都作为目标。KD 和 DPO 拒绝无法完整放入上下文的对话。

三个入口都接受 `--task hard hard.jsonl --sampling-schedule schedule.json`。例如下面的配方在第 21 次更新引入难任务，并以 1 比 3 的权重抽取基础和难任务。配方使用从 1 开始的更新步和相对权重，也可以使用 CPT 的 `replay` 数据源。

```json
[
  {"start_step": 1, "weights": {"train": 1}},
  {"start_step": 21, "weights": {"train": 1, "hard": 3}}
]
```

输出包含原生 tokenizer 快照、输入 checkpoint ID、输入文件 SHA-256、训练参数和前后验证指标。可用 `scripts.base_eval --source cpt` 做 BASE 协议评测，可用 `scripts.fixed_eval --source dpo` 做固定集评测。DPO 留出偏好准确度按参考校正后的奖励差计算，平局记 0.5。

当前入口采用单进程 FP32，在内存中保存预编码数据。`--accumulation-steps` 控制每次更新的样本或偏好对数量。普通目标按有效 token 加权，DPO 按偏好对加权。相同文件哈希会触发训练与验证重叠检查，逐行去重由数据准备流程负责。

## 开源参考

- [Hugging Face Transformers 因果语言建模](https://huggingface.co/docs/transformers/tasks/language_modeling)
- [Hugging Face TRL DPOTrainer 源码](https://github.com/huggingface/trl/blob/main/trl/trainer/dpo_trainer.py)
- [PyTorch 温度缩放与知识蒸馏示例](https://github.com/pytorch/tutorials/blob/main/beginner_source/knowledge_distillation_tutorial.py)

在已安装项目 CPU 依赖的环境中运行 `uv run --extra cpu pytest tests/test_stage_training.py`，验证四条入口路径、检查点回读、历史回答掩码和课程切换。

## 中断恢复与阶段验收

使用 `--save-every N` 定期发布原生检查点。收到 SIGINT 或 SIGTERM 时，程序在完成当前优化器更新后保存并退出。使用原命令和 `--resume-step N` 从输出目录最新的已发布更新继续执行。恢复时检查源模型、教师或参考模型、数据 SHA-256、课程、总步数、精度及执行环境，并恢复 AdamW 与采样随机状态。旧的模型级产物可作为初始化权重。

使用 `python -m scripts.stage_pipeline pipeline.json` 顺序执行 CPT、KD 和 DPO，并以显式上游 checkpoint ID 绑定下游阶段。以下是单阶段示例。路径相对于运行命令时的工作目录。增加阶段时，每个阶段使用独立的 `output_dir`。

```json
{
  "version": 1,
  "source": {"dir": "cache/base_checkpoints/base", "step": 1000},
  "stages": [{
    "name": "domain",
    "mode": "cpt",
    "output_dir": "cache/cpt_checkpoints/domain",
    "steps": 200,
    "args": ["--train", "domain-train.jsonl", "--validation", "domain-val.jsonl",
             "--replay-validation", "general-val.jsonl", "--save-every", "25"],
    "gates": [{"split": "replay_validation", "metric": "loss", "op": "max_increase", "value": 0.05}]
  }]
}
```

门槛支持 `min`、`max` 和 `max_increase`。门槛失败会保留检查点供分析并停止下游。再次运行同一清单会复核已完成阶段，或继续最近一次已保存的训练更新。此调度入口覆盖新增的三个原生阶段，BASE、SFT 和 RL 仍有各自的训练入口。

续训设计参考了 [Hugging Face Trainer](https://huggingface.co/docs/transformers/main_classes/trainer) 和 [PyTorch 检查点示例](https://pytorch.org/tutorials/beginner/saving_loading_models.html)。
