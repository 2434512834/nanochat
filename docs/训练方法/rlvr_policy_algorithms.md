# RLVR 策略更新

使用 `scripts.rlvr_train`，或在训练编排的 `rlvr` 阶段传入相同参数。保留现有分词器、模型结构和独立验证集。下列示例共用一份源模型，每个实验使用单独的输出目录。运行前在 WSL 中设置源目录、步数、训练文件、验证文件和新的输出根目录。

```bash
common=(--source-dir "$SOURCE" --source-step "$STEP" --train "$TRAIN" --validation "$VALIDATION"
        --steps 100 --verifier mixed --reply-budget 128 --group-size 4 --policy-epochs 2)
python -m scripts.rlvr_train "${common[@]}" --output-dir "$OUT/gspo" \
  --advantage gspo --clip-low 0.001 --clip-high 0.001
python -m scripts.rlvr_train "${common[@]}" --output-dir "$OUT/dapo" \
  --advantage dapo --clip-low 0.2 --clip-high 0.28 --dynamic-retries 3 \
  --overlong-buffer 32 --overlong-penalty 0.5
python -m scripts.rlvr_train "${common[@]}" --output-dir "$OUT/ppo" \
  --advantage ppo --gamma 1 --gae-lambda 0.95 --value-coef 0.5 --value-clip 0.2
```

三种算法默认每次采样更新两轮。训练时旧策略概率固定，`--policy-epochs 1` 仅对新策略更新一次，首轮新旧概率相同。可选 `--kl-coef` 使用源模型作为固定参考。每轮更新计入优化器预算，复用轨迹不重复计入采样预算。验证始终按原验证器评价。

## GSPO

只在助手动作位置求新旧对数概率差的序列均值，然后取指数并对整个序列裁剪一次。每条轨迹权重相同。优势来自组内相对奖励，不能对不同回合再分别折扣。启用参考模型时每条轨迹的 KL 取动作均值。

## DAPO

保留非对称裁剪、等分组重采样、全局动作数归一化。软惩罚默认关闭以保留原有配置语义。设最长单轮回复长度为 L，单轮上限为 B，缓冲宽度为 W，惩罚上限为 P。启用后训练奖励减去 `P × clamp((L - B + W) / W, 0, 1)`。示例中 96 个动作以内无惩罚，112 个动作扣 0.25，128 个动作扣 0.5。计入助手结束符，忽略提示词及工具观察。验证命中数在扣分前记录，扣分前或扣分后全部同分的组均触发动态重试。用尽重试且全局无有效组时拒绝更新。

三种方法均在计算策略概率时使用采样温度。旧版以非 1 温度采样的 DAPO 检查点不能按新版目标精确续训，可作为新阶段的源模型。

## PPO

共享策略主干，增加 FP32 线性价值头。每条轨迹只在最后一个动作获得终局奖励。GAE 在动作序列上反向累计，终止状态价值为零。固定旧价值、旧概率、优势及回报，在同一批样本上同时优化裁剪的策略损失和裁剪的价值损失，使用跨 rank 的全局动作数归一化。允许每个问题只采一条轨迹，等分组也可学习。所有轨迹的优势全为零时拒绝更新。

PPO 支持普通 AdamW、单进程和数据并行。不支持联合控制、专家并行、持续学习、组内动态重试、跨任务归一化及 Agent 更新审计。训练检查点的各 rank 优化器分片保存 `rlvr_critic`，模型权重仍按原 GPT 格式发布。精确恢复需要完整分片，使用原参数加 `--resume-step`。作为下一阶段源模型时仅继承策略。

## 待验收

新增 `tests/test_policy_algorithms.py` 覆盖比值与梯度、长度边界、GAE、价值裁剪、原生入口更新和中断恢复。后续需在 WSL 运行该文件与既有奖励、分布式、检查点回归，用真实采样对照 FP32/BF16、单卡与多卡参数、恢复轨迹、显存和吞吐。当前开发未执行这些验证。
