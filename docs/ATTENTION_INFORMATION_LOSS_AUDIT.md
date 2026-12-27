# 注意力与信息损失审计

以 query 行内下标 q 表示已经处理的历史。在连续 Dense 路径，`nanochat/attention/config.py:116–143` → `dense.py:77–130` → `flash_attention.py:307–330, 576–697` 给出历史范围 `[max(0,q-W), q]`，左窗 W < 0 时起点为 0。默认所有层 W=配置序列长，行长不超过该值时可访问所有行内因果位置。窗口外的训练行和请求拥有各自独立的输入。

生产配置入口为 BASE `--attention`、`--window-pattern`、`--long-window`、`--short-window`、`--dsa-top-k`、`--qsa-budget`、`--sparse-budget` 与 `--attention-block-size`。SFT 和生成从 checkpoint 读取模型的注意力类型与窗口。`--fa2-mode` / `--fa2-chunk-size` 控制 BASE 计算分块，Engine 的 `prefill_chunk_size` 控制推理计算分块。文档和位置策略可在 GPT 层显式传入，生产训练 CLI 缺口见分段报告。

| 分支与代码位置 | 精确检索范围和历史缺口 | 默认 / 处理 / 验证 |
|---|---|---|
| `L/S`、`swa-gqa`、`gdn+swa`、`mamba+swa`、`rg-lru+swa`，`attention/config.py:91–146`、`model_config.py:149–191` | S 单层最多 W 个历史 token 和当前 token；普通 S/L 最后一层为 L。L 保证覆盖训练行，超出配置的左窗边界时仍有上限。混合结构中上层全局读与前层局部读的可见性分别计算。 | 默认全 L；保留各开关。KV/context 回归见消融报告。 |
| `LongNet/Longformer/BigBird/Reformer`，`attention/patterns.py:27–161` | LongNet 当前块与同扩张段的同余采样；Longformer 普通 query 近窗加位置 0、block_size 两个全局键；BigBird 再加最多两个不同因果历史块；Reformer 仅同任一哈希桶且优先排除 self，空时回退 self。均存在未直接读取的历史。 | 选配；保持注册分支。结构静态核验。 |
| `Linformer/Infini`，`patterns.py:163–259` | 当前块为逐 token，前块压为秩 `max(1, block_size//4)` 槽或有限关联记忆。原始历史不可逐 token 查询。 | 选配；保留。结构静态核验。 |
| MoBA/MSA/NSA，`blocks.py:127–233` | MoBA/MSA 每路选当前块和最多 budget−1 个已完成历史块；NSA 读局部窗、选中的最多 budget 个已完成块及其他可见已完成块的摘要。 | 选配；统一保留 block_size 和 budget。结构静态核验。 |
| CSA+HCA+SWA / H-Transformer，`blocks.py:236–328` | CSA/HCA 近窗加池化槽，CSA 分支对完成槽额外 top-k，HCA 使用较大压缩步长；层次注意力逐层读先前兄弟块的汇总。 | 选配；保留。结构静态核验。 |
| DSA/QSA/CSA2，`dsa.py:57–123`、`qsa.py:288–344,365–406`、`csa2.py:131–224` | DSA 读最多 K 个选中键；QSA 长行按组选择，选配路径至多 `budget+group−1` 候选，短行存在 whole 分支；CSA2 按池化历史及选中槽读出。索引可覆盖远处，低排名历史没有逐 token 通路。 | 选配；budget、selector 和复用保留。结构静态核验，稀疏内核未作质量对照。 |
| Recurrent/Linear/SSM，`attention/gdn.py`、`recurrent.py`、`linear.py`、`kernel_linear.py`、`ssm.py` | 历史经过状态更新、衰减或有限特征累积。可有任意远的间接依赖，旧 KV 无法逐 token 恢复。混合全局层有独立历史策略。 | 选配；保留。结构静态核验。 |
| MLA、Gated、Differential、TPA、YOCO/Gemma KV sharing，`mla.py`、`gated.py`、`projections.py`、`sharing.py:32–91` | 表示压缩、门控或共享与位置裁剪是不同维度。MLA latent cache 存每个位置的投影；YOCO/Gemma 按层窗调度，部分层读共享 KV 的局部后缀。 | 选配；保留。结构静态核验。 |
| 计算分块，`fa2_train.py:54–93`、`flash_attention.py:467–493`、`blocks.py:19–32` | 以原 causal/window 规则构建 query tile 与前缀。SDPA GQA 的分块只影响暂存；blocks 内存分块和选块规则分别生效。 | FA2 segmented 选配；保留。 |
| Sampling Top-k，`engine.py:239–289` / `gpt.py:1199–1233` | 限制下一个 token 的候选，已输入 token 的注意力范围仍由模型决定。 | 采样选项。与 DSA top-k 分开验收。 |

索引路径还覆盖 CUDA/Triton 及候选复用模块 `ada_train`、`indexed_train`、`index_reuse`、`indexer_loss`、`selection`、`sparse_cuda`、`flashinfer_qsa`、`qsa_index*`、`qsa_triton`、`compression`。这些模块依从所属架构的预算、mask 和 cache 规则。计算分块和参考模式动态回归通过了 `test_fa2_train.py`、`test_attention_patterns.py` 和 `test_attention_blocks.py`，共 17 项。专用稀疏内核及缺口见 [架构消融报告](ARCHITECTURE_ABLATION_REPORT.md)。
