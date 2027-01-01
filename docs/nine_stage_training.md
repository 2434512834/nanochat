# 九阶段正式训练入口

在 WSL 中使用 `scripts.formal_stages` 和 `formal-window-v2` 配置。阶段顺序为 BASE → CPT → Context Extension → SFT → Cold Start → Distillation → RLVR → Joint Training → DPO。正式分段须连续，并从记录中已晋级的相邻阶段开始。恢复须使用原计划和原输出目录。`--rollback` 从已晋级的决策创建新的训练分支。

`configs/training/nine_stage_formal.example.json` 是面向本机 RTX 4060 Ti 的配置模板。运行前在配置副本中绑定冻结的 Tokenizer 目录与 SHA-256、冻结的 SFT 配方、已审核的蒸馏和偏好数据，以及相应的教师权重、预算、上下文与评估资产。模板采用现有 D32 硬件与数据配置入口，模型规模仍需资源预检。本机实测容量、真实训练和模型质量需单独验收。缺少阶段所需绑定时，入口会在创建正式运行目录之前拒绝启动。

```bash
python -m scripts.formal_stages --config configs/training/nine_stage_formal.example.json --run
```

该命令在原始模板上用于核验缺资产拒绝。准备正式资产后，将 `--config` 指向绑定后的配置副本。分段运行时使用 `--start` 与 `--end` 或 `--only`，并将 `--checkpoint` 指向上一段的 `cycle/promoted.json`。预训练阶段还会核对阶段验证结果，Joint Training 在启动时要求 `--joint-policy` 和多任务数据，晋级时核对 checkpoint 中实际保存的 JointControl 状态。

`configs/training/formal_cycle.json` 仍是旧 D32 / MID 计划。`configs/training/a800_6h_formal.json` 是该计划的旧窗口配置。历史复跑和非连续研究分段继续通过旧入口。它们的实验记录与正式九阶段验收应各自解读。
