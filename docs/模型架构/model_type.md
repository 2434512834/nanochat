# 选择稠密或 MoE 前馈层

在 WSL 中运行 `python -m scripts.base_train` 时，将下列选项追加到原有训练参数中。

| 训练参数 | 每个 Transformer 块的前馈层 |
| --- | --- |
| 省略参数或 `--model-type dense` | 一个稠密 MLP |
| `--model-type moe` | 8 个路由专家，每个 Token 选择 1 个 |
| `--model-type moe --experts 16 --expert-top-k 2 --shared-expert` | 16 个路由专家，每个 Token 选择 2 个，另有 1 个始终激活的共享专家 |

旧命令单独指定 `--experts N` 仍可启用 MoE。专家数至少为 2，Top-K 必须小于路由专家数。每个专家沿用同一套 FFN 宽度和激活函数。当前实现仅支持设备内路由，不能与训练选项 `--fp8` 同用。

断点续训时可省略这些选项，训练入口从检查点恢复架构。显式指定冲突的架构会报错。切换架构请使用新的模型标签从头训练。

前馈层选择和稀疏路由位于 [experts.py](../../nanochat/training_routes/experts.py)，参数解析位于 [architecture.py](../../nanochat/training_routes/architecture.py)。检查点继续用 `experts=0` 表示稠密模型。
