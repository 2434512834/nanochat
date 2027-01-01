# 注意力与编译执行模式

CUDA 训练默认使用 BF16。需要数值诊断时显式使用 `--compute-dtype=float32`；
该选项不改变模型结构或 tokenizer。

## 注意力后端

`--attention-backend` 可以选择 `auto`、`sdpa-math`、`sdpa-flash`、
`sdpa-efficient`、`sdpa-fa2`、`fa2`、`fa2-torch`、`fa3`、`fa4`。
`auto` 使用 PyTorch SDPA 自动分派，不加载第三方 FlashAttention 扩展。
`sdpa-flash` 和 `sdpa-fa2` 均固定 PyTorch 的 Flash SDPA 内核；
`fa2-torch` 是单独保留的 PyTorch FA2 对照路径。外部 `fa2` 必须已安装。
旧的 `sdpa` 选项仍保留 BF16 训练时的 Math 数值参考行为。
比较外部 FA2 的梯度与首步更新时，显式选择 `sdpa-fa2` 作为 PyTorch 对照。
在无文档掩码、全因果的 CUDA BF16 标准 GQA 训练中，这两条路径都将缩放系数折入 Q，
并将内核的 softmax 缩放设为 ln(2)。该变换保留原有的分数公式。
`sdpa-flash` 仍使用普通缩放。严格比较的构建步骤见[开发指南](../CONTRIBUTING.md#fa2-梯度验收)。

A100 和 A800 共用 `a100a800` SM80 配置，BF16 默认选择外部 FA2。
FA3 在 Ampere 上仅供显式实验，常规基线仍是 FA2。
FA4 仅供 Hopper/Blackwell 显式实验，不进入 SM80 默认配置，
且目前没有 KV Cache 接口。

## BASE 整模型执行模式

| 模式 | 启动参数 | 整模型 Compile | 外层 CUDA Graph |
| --- | --- | --- | --- |
| A：Compile Only | `--cuda-graph=off` | 开 | 关 |
| B：Graph Only | `--cuda-graph=on` | 关 | 开 |
| C：Compile + Graph | `--cuda-graph=on --compile-graph-model` | 开 | 开 |

A100/A800 单卡默认使用模式 A；多卡的外层 CUDA Graph 会被阻止，
满足整模型编译条件时同样使用模式 A。模式 C 由外层显式 Graph
负责捕获，整模型 Compile 关闭 Inductor 内部 CUDA Graph。
三种模式都默认关闭 Projection Compile 与 RMSNorm Compile。
局部编译源代码保留，显式启用局部编译时不能再组合整模型 Compile。
严格复现、部分混合架构和监控配置可能要求 eager 执行；
日志中的 `Execution mode` 会记录实际选择。
