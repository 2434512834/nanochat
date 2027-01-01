# 更新记录

## Unreleased

- 提供 `python -m nanochat` 作为训练、语料处理、评估、推理、量化及验证入口。
- 统一 A100、A800 和消费级 GPU 脚本。通过 Python 启动器选择 CPU、H100 或自动识别 CUDA GPU。
- 将训练配方集中到 `configs/`，把语料样例和评估输入放到独立目录。BASE 和 SFT 支持带版本、严格校验的 JSON 配方。
- 历史审计快照和重复运行报告可按发布基线从 Git 历史取回。
- 增加锁定依赖的 CPU CI 和可手动触发的 CUDA 验证。
