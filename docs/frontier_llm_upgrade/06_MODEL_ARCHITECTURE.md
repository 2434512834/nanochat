# 架构与容量预检

## 修改前基线

当前 main 与 origin/main 均为 `2d1f7f6f6857ed4c68440af4072abd8a38b89a0e`。
已有未提交的 `eval/zh_generation.py`、`scripts/formal_plan.py`、`scripts/launch_text.py`、
`scripts/sft_cycle.py`、`scripts/training_cycle.py` 和外部验证、数据、历史实验产物。
不改这些文件、正式模型配置、优化器、Git 索引或检查点。Linux 单进程测试由主任务集中执行。

新入口 `scripts.frontier_capacity` 只读 `scripts.training_cli.base_parser`，
经 `scripts.model_scale.preview_model → build_model_meta → GPT` 创建 meta 形状，
`bind_model_config` 校验配置并绑定摘要，`ModelStats` 核对参数和 FLOPs。
计量结果仅用于架构预检，不写回任何训练、推理、评测或发布入口。

## 历史风险与计划

异步流和 KV 生命周期不涉及真实设备或缓存。数值风险检查非有限速率与整数计量。
训练预算和上下文风险用 12K 不整除与整步预算边界检查。配置哈希、分词词表填充和
专家激活量分别核对，避免把形状预测当成检查点恢复结果或实际路由。
分布式只有通信体积公式，不拉起进程、不验证。性能风险重点是错误利用率和显存承诺，
没有显式速度假设不得报告训练时间。回归采用 D32 已有合同、GQA 与 MoE 形状、纯 JSON 和异常退出。

## 已有链路与本轮边界

模型配置由 `scripts.training_cli`、`nanochat.training_routes.architecture` 和
`nanochat.model_config.GPTConfig` 负责。`scripts.model_scale.preview_model` 从同组解析参数创建
`GPT` 及真实层对象。`nanochat.model_config.bind_model_config` 与 `parse_model_config`
负责配置版本、结构和摘要。训练、续训和推理仍由各自入口通过 `checkpoint_manager`
保存及加载权重、分词器与配置。形状预检只能验证到构建和配置绑定。

| 能力 | 实际入口和限制 |
|---|---|
| Dense、MHA、GQA、MLA | `nanochat.attention.attention_class` 选择 `CausalSelfAttention` 或 `MultiHeadLatentAttention`。`head_layout` 要求 KV 头数整除查询头数。本轮基准为 GQA-4 |
| GDN、KDA、QSA、CSA、混合注意力 | 已注册 `gdn`、`gdn+qsa`、`kda+dsa`、`kda+gated-mla`、`csa2` 等路径，按层选择专用模块。此次容量网格未为这些混合路径外推显存 |
| DSA | `DeepSeekSparseAttention`，保留 `top_k=128`、`score_gap=4` 和原保护条件。元模型不会经过索引、稀疏选择或反向重算内核 |
| MoE | `training_routes.experts.build_ffn → SparseExperts`。本轮固定 GQA-4，每层 8 个同宽专家，每 Token 选 2 个。真实路由不均、通信和吞吐尚未测量 |
| SwiGLU、Pre-Norm、RMSNorm | `Block.forward` 在注意力、MLP 前归一化。`norm` 调用 RMSNorm。SwiGLU 由 `ffn.resolve_ffn_width` 按 8/3 比例向上对齐至 128 |
| RoPE | `training_routes.rotary` 原生基数 100000，`hprope` 默认 1000000 和 0.5 部分旋转，旋转宽度必须为正偶数。扩展路径的资格须按具体架构校验 |
| MTP、残差、初始化 | 保留 `PredictionLayer`、`DepthMixer`、`GPT.init_weights` 及数据通路。容量样本关闭 MTP，采用原生残差配置，未初始化真实权重 |
| Embedding、LM Head、Loss、共享权重 | 词表对齐后分别计数 `transformer.wte` 与 `lm_head`。本组未绑定两者权重。损失在训练时按实际配置选择，不能从 meta 推断有效监督或梯度 |

## 单变量试验边界

三种容量样本共享词表、注意力头维、深度、宽度、FFN、精度与上下文，DSA 固有的 KV 和索引器结构会改变参数量。
GQA 与 MoE 比较仅改变前馈路由结构。容量比较不代表训练收益。
常规 GQA 路线应固定数据指纹、初始权重中同形状张量、FIM、FFN、批量、有效监督、学习率、种子、
计算精度和每个验证点。只调整 RoPE 基数、旋转比例或注意力类别之一，再独立验证组合。
不能拿同时修改过 FIM 和残差的 `plain` 方案当作纯注意力对照。
原生 DSA 正式路线保持原样。其他注册模块的逐层数值、训练、保存、恢复、性能均未在该预检中执行。

## 实测范围

**PASS WITH LIMITATIONS**。主任务在 Linux 单进程执行
`python -m pytest -q --tb=short tests/test_frontier_capacity.py`，9 项通过，用时 3.69 秒。
`python -m scripts.frontier_capacity --json` 成功输出 36 行结构化模型记录。
检查覆盖 D32 与 `runs/d32_preflight.json` 的参数和宽度、MoE 激活量、词表填充、
12K 整除、非法输入及无默认时间预测。原始证据为 `raw/capacity.log` 和 `raw/scale.json`。
预检只创建形状。所有模型的设备容量、训练更新、检查点恢复和推理均须另验。
开发期间另有并行提交，后续只读复核见 `cd653c8`，本入口未改 Git 索引或模型路径。
