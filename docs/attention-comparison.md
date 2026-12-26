# 注意力对比实验

[训练对比配置](../runs/attention_comparison.json) 包含 48 组实验，覆盖需求表的 40 行及 8 组基线和消融。只改一组时，编辑对应的 `variants` 条目。改所有组的训练预算时，编辑 `base`。脚本把 `base` 单独作为 `baseline` 运行，其余条目只覆盖列出的字段。

- [架构配置](../nanochat/attention/config.py) 定义 44 个 `--attention` 取值、KV 头数、最小层数和窗口布局。[分派入口](../nanochat/attention/__init__.py) 按层构造模块。另有 4 种组合通过已有开关区分。
- [训练参数](../nanochat/training_routes/architecture.py) 和 [模型配置](../nanochat/model_config.py) 管理可调参数、有效性和检查点绑定。[模型预览](../scripts/model_scale.py) 和正式训练都使用同一套架构选项。
- 表中的名称沿用需求清单。各项是 nanochat 内的机制级参考实现，使用统一的主干、训练目标和推理接口。层数、投影、分块方式和内核与各家原模型可能有差异，结果只代表当前配置和本仓库实现。

## 需求清单与运行参数

第三列为 `--attention` 后面的参数。第二列可直接在 JSON 和训练汇总中检索。完整的预算与窗口参数以 JSON 为准。

| 清单项 | 训练实验名 | 架构及必要开关 | 本仓库实现 |
|---|---|---|---|
| Qwen4 | `gdn-qsa` | `gdn+qsa` | GDN 和按块检索的 QSA |
| Hy4 Preview | `mla-gated-dsa-indexcache` | `gated-dsa+indexcache --dsa-mla` | 潜在 KV、门控 DSA、相邻层复用索引 |
| Kimi K3.1 Pro | `kda-dsa` | `kda+dsa` | 通道衰减 KDA 和门控 DSA |
| DeepSeek V4.1 Flash | `csa2` | `csa2` | 压缩稀疏、局部窗口和跨层复用 |
| DeepSeek V4 | `csa-hca-swa` | `csa+hca+swa` | CSA 与 HCA 交替，各层都有局部窗口 |
| GLM-5.3 / DeepSeek V3.2 | `dsa-mla` | `dsa --dsa-mla` | 潜在 KV 和 DSA 选择器 |
| GLM-5.3 Flash | `kda-mla-dsa` | `kda+mla+dsa` | KDA 和使用潜在 KV 的 DSA |
| Mistral 5 / Nano | `gdp-sparse-mqa` | `gdp+sparse-mqa` | 门控 DeltaProduct 和单 KV 头稀疏注意力 |
| Kimi K3 | `kda-gated-mla` | `kda+gated-mla` | KDA 和门控 MLA |
| Kimi Linear | `kda-mla` | `kda+mla` | KDA 和 MLA |
| Qwen3.5 | `gdn-gated-full` | `gdn+gated-full` | GDN 和门控全局注意力 |
| MiniMax M3 | `msa` | `msa` | 学习块索引、按组取块内最大分数、保留当前块 |
| MiniMax-01 | `lightning-full` | `lightning+full` | 带分头衰减的 Lightning 和全局 Softmax |
| [Gemma 4 E2B / E4B](https://huggingface.co/docs/transformers/model_doc/gemma4) | `gemma-kv` | `gemma-kv` | 局部与全局交替，上半层按类型复用下半层 KV |
| Gemma 3 | `swa-full-gqa` | `gqa-2 --window-pattern SSSL --short-window 512` | 三层局部 GQA 加一层全局 GQA |
| [Llama 4](https://huggingface.co/docs/transformers/model_doc/llama4) | `chunked-nope` | `chunked+nope` | 块内 RoPE 和无位置编码的全局注意力 |
| Mistral 7B | `swa-gqa` | `swa-gqa` | 每层都用滑动窗口，2 个 KV 头 |
| Falcon 7B | `mqa` | `mqa` | 所有查询头共享一个 KV 头 |
| [DeepSeek NSA](https://arxiv.org/abs/2502.11089) | `nsa` | `nsa` | 等步长压缩、块选择和局部三路门控 |
| [Kimi MoBA](https://arxiv.org/abs/2502.13189) | `moba` | `moba` | 按键均值动态路由历史块，保留当前块 |
| Gated DeltaNet | `gdn` | `gdn` | 每层执行门控 Delta 更新 |
| Gated DeltaNet Hybrid | `gdn-swa` | `gdn+swa` | GDN 和滑动窗口 |
| [DeltaProduct](https://arxiv.org/abs/2502.10297) | `delta-product` | `delta-product` | 每个 token 连续三次更新，关闭跨 token 遗忘门 |
| GLA Transformer | `gla` | `gla` | 每个键通道独立的输入相关遗忘门 |
| Microsoft RetNet | `retnet` | `retnet` | 按头多尺度衰减和归一化 |
| Microsoft LongNet | `longnet` | `longnet` | 多尺度分段膨胀采样，按归一化因子合并 |
| [Microsoft Differential Transformer](https://arxiv.org/abs/2410.05258) | `differential` | `differential` | 双路 Softmax，共享 V，学习差分系数 |
| Microsoft Samba | `mamba-swa` | `mamba+swa` | 因果卷积、选择性状态空间和局部注意力 |
| Google RecurrentGemma | `rg-lru-swa` | `rg-lru+swa` | RG-LRU 和局部注意力 |
| Google Infini-Transformer | `infini` | `infini` | 分段内 Softmax 和跨段 Delta 记忆 |
| Google BigBird | `bigbird` | `bigbird` | 局部窗口、可重复采样的历史块和全局位置 |
| Google Reformer | `reformer` | `reformer` | 两轮固定随机旋转 LSH，优先读取同桶历史 |
| Google Performer | `performer` | `performer` | 正交随机正特征，按特征维护归一化状态 |
| Meta Linformer | `linformer` | `linformer` | 对已完成块做低秩序列投影，当前块保留因果注意力 |
| AllenAI Longformer | `longformer` | `longformer` | 局部窗口和文档内固定全局位置 |
| [Microsoft YOCO](https://arxiv.org/abs/2405.05254) | `yoco` | `yoco` | 下半层局部自注意力，上半层共享同一组全局 KV |
| [T6](https://arxiv.org/abs/2501.06425) | `tpa` | `tpa --tpa-rank 2` | 由逐 token 的头因子和通道因子生成 Q、K、V |
| Gated Slot Attention | `gsa` | `gsa` | 每头 16 个带门控的键值槽 |
| AI21 Jamba | `mamba-full` | `mamba+full` | 选择性状态空间和全局注意力 |
| [H-Transformer-1D](https://arxiv.org/abs/2107.11906) | `h-transformer` | `h-transformer` | 邻近块保留原始 KV，远处按二叉层次聚合 KV |

另外 8 组为 `baseline`（全局 `gqa-2`）、`mha`、`gqa-4`、`mla`、`gated-full-gqa`（`gqa-2 --attention-output-gate`）、`dsa`、`gated-dsa-indexcache`（常规 KV）和 `gdp`（含遗忘门）。

## 超参数和实现边界

- 四层混合结构通常按三层递归或分块、一层读取排列。建议深度取 4 的倍数。CSA2 至少 3 层，CSA/HCA 和 IndexCache 至少 2 层，YOCO 至少 3 层。混合分支自行安排窗口，保留 `window-pattern=L`。Gemma 3 用标准 GQA 的 `SSSL` 布局。
- `short-window` 是窗口内历史 token 数，当前 token 另计。`attention-block-size` 是分块或分段长度，默认 16。BigBird 和 Longformer 的全局位置为文档内 0 和第一个块边界。Linformer 的每块投影秩为块长的四分之一，最小 1。TPA 的 `tpa-rank` 默认 2。
- `dsa-top-k` 按键计数。`qsa-budget` 按已完成块中的 token 计数，必须是 4 的正倍数。`sparse-budget` 至少 2，DSA 混合分支按 token、MoBA 和 MSA 按包含当前块的块数、NSA 按选择块数、CSA 和 CSA2 按压缩条目计。短序列或过大预算可能尚未触发裁剪。
- 块稀疏和部分模式分支使用通用 KV、稠密掩码或分块矩阵运算。CSA 的索引分数复用主查询，HCA 步长为 CSA 的 4 倍。H-Transformer 保留细粒度查询。Infini 在解码时用缓存的前缀重新计算分段记忆。TPA 展开因子后写入通用 KV。它们的显存和速度受这些选择影响。
- 实验固定数据种子、模型种子、分文档隔离和位置重置。这样同一文档在拼接序列中的绝对偏移不会额外影响 LSH 或记忆读取。各分支参数量不同。FLOPs 仍按投影和稠密窗口公式估算，无法代表实际稀疏运算量或递归代价。
- 对比配置开启 `verify_training_data`。汇总前从每个检查点核对训练分片签名、各 rank 的打包参数和本次计划的数据种子。结果行中的 `train_dataset_signature` 可用于复核。使用此选项前创建的实验目录保留旧配置，新对比请使用新目录，避免把不同语料的结果混合排名。
- 分块 NoPE 混合模型的局部层只读取当前块及本次追加的 KV。Longformer 在最后一个全局查询之后保留两个全局位置及局部后缀。两者仍使用完整的预分配 KV 缓冲区。差分注意力的两个指数输入若有一个超过 32，会共同下移至最大值为 32，保留两者比值并限制极端权重下的梯度。此范围内与无界公式存在差异。Mamba 在极端步长下用对数域计算衰减。

## 快速检查

在 WSL 的项目 Python 环境中执行。第一条用相同的合成数据检查短程学习，不需要下载语料。第二条检查各层权重更新、四步训练的后两步重放、未来 token 隔离和分段推理。

```bash
python -m scripts.attention_smoke --config runs/attention_comparison.json --steps 32
python -m scripts.branch_validation --device cuda --attention-only --output-dir outputs/attention-replay
```

## 比较验证集 BPB

在 WSL 中设置 `NANOCHAT_DATASET_DIR` 指向含 `train/` 和 `val/` 分片的本地 Parquet 目录，`NANOCHAT_BASE_DIR` 指向已准备 tokenizer 的目录。下列命令分别预览预算和正式训练。默认每组 100 步，每步 32,768 个输入 token，共 3,276,800 个。全跑 48 组需 157,286,400 个输入 token。如需缩小范围，可复制 JSON，仅在 `variants` 保留想测的行。

```bash
python -m scripts.ablation runs/attention_comparison.json --output outputs/attention-comparison --estimate
python -m scripts.ablation runs/attention_comparison.json --output outputs/attention-comparison --execute
```

中断后在相同配置、数据和输出路径下用 `--resume-grid` 替换 `--execute`。查看 `summary.json` 中的验证集 BPB、步数、token 数、参数量和训练时间。`delta_bpb` 是相对基线的差，负值表示验证集 BPB 更低。JSON 顶层添加 `"seeds": [42, 43, 44]` 可按种子配对汇报差值。建议先按 BPB 筛选，再比较达到所需质量的训练时间和解码成本。

只训练一个分支可以直接指定 BASE 超参数。例如，下面使用 32 个 token 一块，最多选择 4 个块。

```bash
python -m scripts.base_train --device-type cuda --compute-dtype bfloat16 \
  --attention moba --attention-block-size 32 --sparse-budget 4 \
  --attention-backend sdpa --cuda-graph off --independent-documents --reset-document-positions \
  --depth 8 --aspect-ratio 64 --head-dim 64 --max-seq-len 2048 \
  --num-iterations 100 --device-batch-size 2 --total-batch-size 32768 \
  --model-seed 42 --data-shuffle-seed 42 --eval-every 100 --eval-tokens 32768 \
  --eval-final-only --core-metric-every -1 --sample-every -1 --model-tag attention-moba
```

## 比较 CUDA 吞吐和显存

```bash
python -m scripts.bench_attention --lengths 512 --repeats 5 \
  --prefill-chunk-size 128 --inference-batch-size 2 --dtype bfloat16 \
  --out outputs/attention-kernels.json
```

省略 `--names` 会跑全部 48 组。只测部分时可加 `--names gqa-2 gdn+qsa msa nsa mamba+swa`。这里使用架构名及四个组合名 `dsa-mla`、`swa-full-gqa`、`gated-full-gqa`、`mla+gated-dsa+indexcache`。

性能测试独立使用 4 层、宽度 512、8 个查询头、词表 8192 的模型，使用固定短序列预算。它不读取训练 JSON。前向和反向计时不含优化器，预填充按指定长度分块，逐 token 解码取 16 步均值。报告中 `kv_buffer_bytes` 表示预分配的 token KV，递归状态和其他临时分配反映在峰值显存中。
