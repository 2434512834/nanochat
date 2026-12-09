# NanoChat 训练系统审计基线

日期为 2026-12-08（北京时间）。分支为 `main`，基准提交为 `431a8debde107d95605fd58f2270761b3ae0b9e9`（Add LCCC adjudication workflow and audit scripts）。审计以实际工作树为准。开始时已有 MID 训练、梯度缩放 helper 和集成测试的未提交改动。审计期间工作树还出现了 launcher、硬件预设、GPT loss 优化和 PRM step credit 等并行改动，另行归因。已有输出、报告、原始数据及 checkpoint 均保留。

| 范围 | 实际入口 | 主要调用链 |
| --- | --- | --- |
| BASE | `scripts.base.base_train` | Parquet 授权与加权分片 → best-fit packer → 目标掩码和可选 token 权重 → GPT loss → AdamW 或 Muon → checkpoint |
| MID | `scripts.mid.mid_train` | 父 checkpoint → 已审计 Parquet → packer 精确快照 → GPT loss → 优化器和验证 BPB |
| SFT | `scripts.sft.chat_sft` | 本地记录或任务混合 → ChatML → 右移的 assistant supervision mask → GPT loss → 优化器和验证 BPB |
| RLVR | `scripts.rl.chat_rl` | verifier → 固定种子 rollout → 奖励与 advantage → policy/critic replay → 更新 |
| 推理 | `chat.engine`、`chat.continuous_batching`、`chat.serve_http` | ChatML prefill → dense/paged KV → 采样与停止 → UTF-8 流式输出 |
| 评测 | `scripts.evaluation`、`tasks` | BPB、ChatCORE/中文题、自由生成与 paired behavior、RL Pass@k、tokenizer 质量 |
| 编排 | `scripts.pipeline`、`launchers` | 配置校验、依赖计划、运行入口、产物记录 |

WSL2 Linux 内核为 `6.18.58.1-microsoft-standard-WSL2`。Python 使用项目的 WSL `.venv/bin/python`。命令隐藏 CUDA、限制在 CPU 单线程，并使用合成数据与离线测试。沙箱内直接调用 WSL 返回 `Wsl/E_ACCESSDENIED`，经工具自动权限审核后，项目 WSL 命令成功执行。

```bash
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -m pytest -q -m 'not gpu and not network and not slow'
```

基线 **625 passed、14 skipped、19 deselected、135 subtests passed**。2 条警告来自 PyTorch 单进程 checkpoint 测试。命令在本轮代码修改前启动。新增变更由专项测试覆盖。
