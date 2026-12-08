# 仓库地图

| 模块 | 路径 | 检查点 |
| --- | --- | --- |
| 模型和损失 | nanochat/model、nanochat/protocol | GQA、RoPE、mask、加权交叉熵和 z-loss |
| 数据与 tokenizer | data、nanochat/data_quality、nanochat/tokenizer、nanochat/data_loaders | 严格解析、发布、泄漏、指纹、prefetch 跨流 |
| 训练与恢复 | scripts/base、scripts/mid、scripts/sft、nanochat/runtime、nanochat/post_training | 训练预算、梯度裁剪、混合权重、优化器及 checkpoint |
| 评测与推理 | tasks、scripts/evaluation、chat | BPB、评测配对、上下文、KV Cache、HTTP |
| 部署编排 | quantization、scripts/checkpoint、scripts/pipeline、nanochat/pipeline、launchers | 量化发布、原生产物、流水线与启动参数 |
| 证据与回归 | tests、audit、reports | CPU/GPU 门禁、故障注入、历史范围与日志 |
