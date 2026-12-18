# 中文对话与在线后训练实验

所有命令从 WSL 项目根目录执行，使用已训练且带 checkpoint_id 的聊天模型。先设置 SOURCE 和 STEP。输出路径必须尚不存在。建议先在模型副本上评估。全部命令均在本机执行。

## 参考来源与差异

基于 Hugging Face TRL v0.15.2 的公开算法和数据约定独立编写。上游采用 [Apache 2.0](https://github.com/huggingface/trl/blob/v0.15.2/LICENSE)。没有引入上游训练器依赖或复制源文件。

- [RewardTrainer](https://github.com/huggingface/trl/blob/v0.15.2/trl/trainer/reward_trainer.py) 使用偏好分差的负对数 sigmoid。这里冻结 nanochat，回答正文隐状态取平均后训练线性头。成对模式不使用偏置。
- [PRMTrainer](https://github.com/huggingface/trl/blob/v0.15.2/trl/trainer/prm_trainer.py) 与 [步骤数据说明](https://huggingface.co/docs/trl/v0.15.2/en/prm_trainer) 提供逐步标签约定。这里按换行累积前缀，各步独立编码，耗时随步骤数增长。
- [OnlineDPOTrainer](https://github.com/huggingface/trl/blob/v0.15.2/trl/trainer/online_dpo_trainer.py) 和 [在线偏好训练说明](https://huggingface.co/docs/trl/v0.15.2/en/online_dpo_trainer) 支持当前策略采样和在线排序。本地复用冻结 DPO 参考模型及上述评分头。
- [GKDTrainer](https://github.com/huggingface/trl/blob/v0.15.2/trl/trainer/gkd_trainer.py) 提供学生轨迹混合采样思路。这里使用仓库原有 KL 损失，未实现完整广义 Jensen–Shannon 散度。

## 中文配方

```bash
source .venv/bin/activate
python -m scripts.dialogue_zh --source-dir "$SOURCE" --source-step "$STEP" --output outputs/zh18
python -m scripts.stage_pipeline outputs/zh18/pipeline.json
```

data/dialogue_zh.tsv 是 GPT 编写并自审的 31 条实验样例，未独立复核。竖线分隔多轮历史。17 个训练组、7 个开发组和 7 个测试组。训练目录不导出测试组。每阶段默认两步，仅供实验，不能用于正式质量结论。CPT 前后半段问题与答案采样权重从 3 比 1 调成 1 比 3，同时使用余弦衰减。后续使用 distill 的回答交叉熵和 DPO。主验证损失不得上升，偏好准确率至少为 0.5。未达标会停止后续阶段。这里的 formal 只表示执行既有数据和指标门槛。

```bash
python -m scripts.dialogue_zh --source-dir "$SOURCE" --source-step "$STEP" --evaluate dev --output outputs/zh18/generated.jsonl
```

真实自由生成按原文完全匹配统计，未完成的回答计入失败。开放问题允许多种答案，需另行审阅。上下文过短会报错。不要根据 test 反复选模型。

## 奖励训练与在线偏好

```bash
python -m scripts.reward_train --source-dir "$SOURCE" --source-step "$STEP" --kind pair \
  --train outputs/zh18/reward.train --validation outputs/zh18/reward.dev --output outputs/zh18/pair.pt
python -m scripts.chat_dpo --source-dir "$SOURCE" --source-step "$STEP" --steps 2 \
  --train outputs/zh18/online.jsonl --validation outputs/zh18/online.dev \
  --online-reward outputs/zh18/pair.pt --output-dir outputs/zh18/online
```

奖励头的验证集从训练题组内部划出，在线 DPO 的验证题与奖励头数据隔离。奖励数据是本地小规模 JSONL，要求纯文本 prompt。pair 使用 chosen 和 rejected，outcome 使用 response 和二值 label，process 使用等长的 completions 字符串数组和 labels 二值数组。按验证损失选择最佳轮。仅 pair 和 outcome 可供在线排序。奖励头绑定来源模型，训练状态记录头文件 SHA256。奖励选择可能过拟合，请保留独立测试集。

在线偏好训练使用单卡，最多尝试四次，每次最多 256 个 token。缺少两个完整、不同且分数不等的纯文本回答会终止，不回退到离线标签。训练 prompt 为字符串，验证为静态偏好对。小型随机模型通常无法自然生成有效中文。

## 学生轨迹蒸馏

在原有 scripts.distill_train 教师 logits 蒸馏命令上追加 --on-policy-fraction 0.5 --soft-weight 1。需要同词表教师、单设备和有参考答案的 distill 数据。每次随机选择学生生成的末轮回答或原始回答，在对应位置计算教师分布损失。默认比例为 0，不改变旧训练行为。

## 审核与拒绝采样

```bash
python -m scripts.review_zh --source-dir "$SOURCE" --source-step "$STEP" --output outputs/zh18/candidates.jsonl
python -m scripts.review_zh --candidates outputs/zh18/candidates.jsonl --reviews reviews.jsonl --output outputs/zh18/approved
```

第二条命令需要独立审核者为每条候选提供一条 JSONL 记录，字段为 candidate_id、reviewer、reason 以及布尔值 correct、natural、relevant、safe。审核者标识应包含模型版本。工具校验内容摘要、覆盖率、训练题组和声明的身份，无法认证审核者或核实真实调用。未接入外部 API。四项通过才导出 rft.jsonl。存在未通过的同题候选时，选择通过项最多的一条作为负例写入 dpo.jsonl。保留原始候选和审核记录以便追溯。

## 测试

```bash
OMP_NUM_THREADS=2 python -m pytest -q tests/test_online_reward.py
```

微型 GPT 实际计算奖励特征、执行反向传播并写入检查点。生成器在自动测试中返回固定 token，验证采样调用、训练目标与失败处理。测试不衡量真实生成质量。
