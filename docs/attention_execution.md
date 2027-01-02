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

`kda+mha` 的 MHA 层支持原生 PyTorch SDPA 后端。`scripts.bench_kda_mha` 将 `math`、`flash`、
`efficient` 分别绑定到对应的 SDPA 后端，并在 eager profiler 模式下校验实际算子。
KDA 层的整序列后端独立配置。显式 Flash SDPA 要求连续因果输入，文档打包可使用 `sdpa-math`。

A100 和 A800 共用 `a100a800` SM80 配置，BF16 默认选择外部 FA2。
FA3 在 Ampere 上仅供显式实验，常规基线仍是 FA2。
FA4 仅供 Hopper/Blackwell 显式实验，不进入 SM80 默认配置，
且目前没有 KV Cache 接口。

## 主线与实验分支

BASE 默认架构是 `gqa-2`。`--attention` 帮助和预检报告显示架构的验收状态。
架构状态属于报告元数据。训练和恢复仍按模型配置与后端能力分派。

| 状态 | 适用架构 |
| --- | --- |
| `mainline` | MHA、MQA、GQA-2、GQA-4，使用现有设备策略选择 SDPA 或经配置的 GPU 后端 |
| `validated_on_sm89` | MoBA、NSA 的受限 Triton 路径，以及 KDA+MHA 的 FLA 与 Flash SDPA 组合，在 RTX 4060 Ti 已测形状下通过 |
| `experimental` | MSA、LongNet、BigBird、GLA、RetNet、Mamba 等参考架构，可通过原名称显式选择 |
| `pending_acceptance` | 其他已注册、尚待专项性能验收的架构 |

QSA 和 DSA 的默认后端为 Compact。QSA Triton、DSA Indexed 和 FlashInfer 的实验状态独立于架构，
具体见[稀疏后端说明](sparse_attention_backends.md)。

验收报告分别记录冒烟覆盖、前反向数值对照、实际算子、性能 A/B 和硬件范围。
`scripts.bench_attention` 的 `training_execution` 使用实际前反向采样。
`requested` 记录用户请求，`resolved` 记录模型配置，`observed_backends` 记录 profiler 捕获的算子。
显式固定的 SDPA 内核与实际观测不一致时，基准报错。`--profile-inference` 会分别记录 Prefill 和 Decode，
两段采样都在计时之外。吞吐和峰值显存以同权重、同形状、同掩码及同块预算对照。

## 后训练 GDN/KDA 的 FLA 实验

SFT、GSM8K RL、RLVR、DPO、CPT 和 Distill 可在原训练命令上加
`--compute-dtype=bfloat16 --full-sequence-backend=fla`。需要在 WSL/Linux 项目环境安装
`fla-core==0.6.2`，并使用支持原生 BF16 的 CUDA 设备。适用的 GDN/KDA 层每 token 更新一次、
使用非 grouped-value 布局且头宽不超过 256。严格确定性模式不可启用 FLA。

新阶段默认使用仓库内的递推，续训则继承同阶段 checkpoint 的后端设置。
DPO 和 RLVR 对同一父模型的参考评分使用相同的递推策略。

CUDA 上无 KV cache 且序列长度至少 8 时调用 FLA。打包输入按文档偏移量重置状态。
短序列和带 KV cache 的生成使用仓库内的递推。
`python -m pytest -q tests/test_posttrain_fla.py` 可检查 CUDA 内核、数值、文档隔离和断点恢复。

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
