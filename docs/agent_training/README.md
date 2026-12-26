# 中文 Agent 训练

本目录描述本地 Dense 模型如何从真实工具交互学习。当前交付包括开发代码、配置和回归用例。**尚未执行任何验证或训练**。工具回放、模型自主完成、优化器更新和泛化各有独立证据。

| 目标 | 文档 |
|---|---|
| 了解职责、调用关系、版本边界 | [01 架构](01_ARCHITECTURE.md) |
| 接入工具、权限、状态和约束 | [02 工具协议](02_TOOL_PROTOCOL.md) |
| 生成、重放、隔离和蒸馏数据 | [03 数据](03_DATASET.md) |
| 训练动作和最终回答 | [04 SFT、05 KD、06 DPO](04_SUPERVISION.md) |
| 运行交互训练、查看真实更新和奖励 | [07 RLVR、08 奖励](07_RLVR.md) |
| 提问、看轨迹、分开评测 | [09 推理和评测](09_EVALUATION.md) |
| 选择硬件、预览、正式训练和恢复 | [10 命令与资源](10_FORMAL_RUN.md) |
| 阅读开发基线、风险和未验收项 | [11 开发与审计报告](11_AUDIT_REPORT.md) |
| 后续执行五分钟离线检查 | [12 轻量验收](../../实验报告/专项测试/12_SMOKE.md) |

## 开始前

在 WSL Linux 的仓库根目录使用项目 Python 环境，模型与数据均在本地。以下命令是后续操作说明，本轮没有执行。`MODEL` 和 `STEP` 应指定已有、可信的 nanochat 原生检查点。不要把未训练的示例模型用于能力结论。输出选择新的目录。

```bash
export NANOCHAT_OFFLINE=1 NANOCHAT_DENY_EXTERNAL=1 WANDB_MODE=disabled
export MODEL=/path/to/local/checkpoints STEP=100
export DATA=out/agent-zh
python -m scripts.agent_data generate --output "$DATA" --sample-count 304 --seed 42
python -m scripts.agent_data check --input "$DATA"
python -m scripts.agent_pipeline --config runs/agent_tool_smoke.json \
  --source-dir "$MODEL" --source-step "$STEP" --data "$DATA" \
  --output-dir out/agent-preview --dry-run
```

数据生成会在独立模拟环境回放每条参考动作，再发布四种视图。上面的预览需要检查点和数据，读取模型元数据、词表和输入文件，不训练、不执行评测、不写计划。硬件模板要求源模型上下文至少 2048，可在配方副本中调整。过长轨迹整条拒绝。

默认使用项目的聊天特殊符与 Regex 分词，正式模型沿用原检查点的 13000 词表。不会重训 BPE、访问商业接口或申请云资源。普通聊天和工程修复任务继续使用原入口，`runs/project_agent.json`、`runs/formal_cycle.json` 均保留。
