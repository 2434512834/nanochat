# 稀疏 Attention 后端

QSA 与 DSA 使用独立参数选择后端。未指定时，新 QSA 训练选用 Compact，
新 DSA 训练选用 Compact。`--attention-backend` 仍负责普通稠密 Attention，
`--full-sequence-backend` 负责整序列执行策略，不表示 QSA/DSA 算子类型。

| 路线 | 参数 | 后端 | 用途 |
| --- | --- | --- | --- |
| QSA | `--qsa-attention-backend=reference` | Reference | 正确性参考 |
| QSA | `--qsa-attention-backend=compact` | Compact | 通用后备实现，新的默认值 |
| QSA | `--qsa-attention-backend=triton` | Triton | CUDA 训练实现，要求安装 Triton |
| DSA | `--dsa-backend=compact` | Compact | 通用选中键 gather，新的默认值 |
| DSA | `--dsa-backend=indexed` | Indexed | 受硬件、形状和执行模式限制的 CUDA BF16 候选实现 |
| QSA 推理 | `--qsa-attention-backend=flashinfer` | FlashInfer | 显式启用的推理后端，不支持训练 |

训练 CLI 不接受 QSA FlashInfer；Chat CLI 可以在加载 QSA checkpoint 时将它作为
推理覆盖项。缺少相应扩展或不满足硬件条件时，显式后端报错，不会静默切换。

旧 checkpoint 中的 `legacy`、`triton-block` 和旧 DSA 实验策略名称仍可按原配置
加载，以保留历史绑定与续训能力；新命令行不提供这些名称。
