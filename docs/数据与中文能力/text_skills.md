# 文字能力短测指南

在云端 Linux 的 nanochat 根目录运行。复用已有环境和原生检查点。以下示例将 `SOURCE` 和 `STEP` 作为已有检查点目录及步号，输出使用新目录。结论与失败案例见[审计报告](../../实验报告/模型与能力验证/text_skills_validation.md)。

## 先检查模型当前能力

```bash
lab=experiments/text_skills
python -m scripts.text_skills --source-dir "$SOURCE" --source-step "$STEP" \
  --output outputs/skills --max-new 192 --retries 1 --action-budget 9
python "$lab/induction/score.py" --gold "$lab/induction/sample/test_gold.jsonl" \
  --predictions outputs/skills/induction.jsonl
```

可重复指定 `--only planning`、`--only induction`、`--only agent` 或 `--only writing`。默认全部运行。结果含检查点 ID、公开题摘要、停止原因和逐项输出。工具执行关闭，Agent 只操作内存中的模拟需求单。

- **规划和纠错**。模型只接收任务和先后约束。检查器接受所有有效拓扑顺序，返回格式、遗漏、重复或冲突位置。失败时回传草稿和问题，所有尝试共享总生成预算 `max-new × (1 + retries)`。若全部失败则没有通过验收的答案。设 `--retries 0` 可关闭修订。对比首答与修订使用同一次运行中的 first_ok 与 final_ok。
- **归纳**。只向生成器传公开题。选对探查动作才能解锁对应反馈，后续上下文沿用模型自己的回答。标准答案仅用于离线评分。报告单项、七题整组、探查与预测两题、纠正错误与坚持正确两题。换题可用 `python "$lab/induction/make.py" --groups 9 --seed 1129 --out outputs/new-rules`，相应更换 `--induction` 和评分时的 `--gold`。
- **需求 Agent**。三项独立于训练示例的任务，考查补问、同级冲突和批准的变更。只按最后一次有效提交计分。动作预算要足够读两份材料、必要时补问、填写规则和边界、提交。
- **写作**。开发题与训练样例分开。正常停止只说明模型完成了解码。用两组相同题目、相同预算的输出做匿名评审。只向评审者发送 review.jsonl，保密 private.jsonl。逐题先检查硬性要求，记录依据后再评任务、逻辑、细节和表达。

```bash
python "$lab/writing/review.py" check
python "$lab/writing/review.py" blind outputs/skills/writing.jsonl outputs/second/writing.jsonl outputs/review --seed 42
python "$lab/writing/review.py" score outputs/review/review.jsonl outputs/review/private.jsonl
```

## 单独训练规划与修订

```bash
python -m data.plan_repairs --out outputs/plans
python -m scripts.distill_train --source-dir "$SOURCE" --source-step "$STEP" \
  --train outputs/plans/train-sft.jsonl --validation outputs/plans/validation-sft.jsonl \
  --output-dir outputs/repair --steps 2 --device cuda --optimizer adamw --attention-backend sdpa --cuda-graph off
python -m scripts.chat_dpo --source-dir outputs/repair --source-step 2 \
  --train outputs/plans/train-dpo.jsonl --validation outputs/plans/validation-dpo.jsonl \
  --output-dir outputs/prefer --steps 2 --device cuda --optimizer adamw --attention-backend sdpa --cuda-graph off
```

两步只用于验通。训练和验证按情境分开。错误草稿只出现在用户提示或偏好负例。写作、归纳、需求动作沿用相同的原生训练入口，参见 `experiments/text_skills/smoke/run.py` 的数据映射。该脚本生成随机小检查点，在云端 CPU 检查训练接口。

## 已归档的动作、状态和风格控制实验

旧适配器留在原路径，便于复验。新任务优先使用上面的原生自回归训练入口。正式训练与推理均不加载这些预测头。

```bash
python "$lab/control/text_control.py" fit --source-dir "$SOURCE" --source-step "$STEP" \
  --adapter outputs/style.pt --device cuda --steps 36 --feature-cache-mib 16
python "$lab/control/text_control.py" answer --source-dir "$SOURCE" --source-step "$STEP" \
  --adapter outputs/style.pt --device cuda --prompt '缩写这句话，保留人物与动作。奶奶最爱吃自家院子里种的甜葡萄。' \
  --level 2 --tone 温和
```

四档精简与三种语气控制输出，两个分类头从用户提示的最后位置预测动作、状态，不授予任何执行权限。缓存仅保存当前训练内冻结主干的监督位置特征，按实际字节限制，默认 0。一次遍历无复用收益。条件控制的命令行推理保留完整前向。专用增量 KV 试验在长输入出现差异，已移除。标准推理引擎的 KV 缓存保持不变。
