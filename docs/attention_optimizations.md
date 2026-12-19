# 注意力优化与复现

在 WSL 项目根目录使用 .venv/bin/python。原有模型配置省略新增的默认字段，原检查点不需要手工补字段。以下三个训练选项分别用于不同架构，不能同时开启。数值仅为实验起点。

| base_train 选项 | 作用 |
|---|---|
| `--attention gated-dsa+indexcache --index-refresh-threshold 0.9` | 相邻层逐 Token 比较输入向量的余弦相似度。低于阈值时用前层索引器和当前 KV 重新检索。未设置时继续固定复用。动态索引会引入同步，刷新率高时可能较慢。 |
| `--attention gdn+qsa --qsa-multiscale --qsa-budget 128` | 混合 4 Token 微块与最近四个已完成微块的相关度。文档开头没有完整 16 Token 历史时保留微块评分。 |
| `--attention csa2 --csa-learned-pool --sparse-budget 128` | 使用可训练投影与组内 softmax 替代四 Token 均值。引入新参数，需在新模型上训练。 |

## 计算和缓存

- 纯 MLA 的 Engine 自动把每层每 Token 的缓存从两组展开的 K/V 变为一份归一化潜向量和一份共享旋转键。底层手动创建 KVCache 时指定 latent=True。旧的展开格式仍可用。两种缓存不能直接互相 prefill。KDA 与 Gated MLA 混合模型仍使用原缓存布局。
- 当隐藏宽度为 32、四个头、四层、FP32 时，每行每 Token 原缓存为 1024 字节，潜向量缓存为 192 字节。这里仅统计持久缓存张量，注意力中间张量和运行时间另计。吸收投影后浮点运算顺序会改变。
- DSA 只打分到每个查询块末尾。长候选集先确定分界值，再按位置处理同分。Gated DSA 用 FP32 计算 sigmoid。Sparse MQA 将多个查询头作为同一矩阵的行，共享单头 KV。
- QSA 在历史长度超过两倍预算后分块收集选中的微块和未完成尾部。CSA2 的第二层只对初筛的至多 2K 项重新打分，第三层复用结果。首层仍有全历史索引开销。两者都没有消除所有二次规模的中间量。
- GDN、KDA、GDP 在 CPU 线程数不超过 8 且序列长度至少 64 时也可使用分块求解。解码保留逐步递归。极大负对数衰减在 FP32 下溢边界截断，避免前缀差分产生无效值。GDP 的多次写入保持顺序。

## 索引器训练和晋级

在 scripts.indexer_train 中使用 `--sparse-weight 2`，或在 v2 流程 indexer 阶段设置 `"sparse_weight": 2`，使可见位置数超过当前预算的查询获得双倍 KL 权重。默认 1。每批按加权查询数归一化。保留 attention_mass 和 recall 全量指标，新增 sparse_mass、sparse_recall、sparse_queries。没有发生筛选的查询时，两项稀疏质量指标为 null。

**行为变化** 训练入口的 min-mass 使用 sparse_mass 检查，避免短前缀抬高分数。旧实验的阈值需按稀疏查询重新校准。原先发布的检查点仍保留。

## 验证

```bash
OMP_NUM_THREADS=2 .venv/bin/python -m pytest -q tests/test_{attention_upgrades,mla,dsa,gdn_qsa,vendor_attention,delta_chunk,indexer_observer,model_config,kv_cache_gpt,precision_policy,engine,attention_fallback,checkpoint_manager,ngram_extension}.py -rs
```

选择器微基准使用 RTX 4060 Ti、FP32、形状 [2,64,N] 的 ReLU 随机分数、K=64。预热 4 次，每组 10 次调用，以 10 组 CUDA Event 计时的中位数报告单次毫秒。下表比较两种候选算法，短行最终保留原排序。

| N | 稳定完整排序 | 分界值筛选 |
|---:|---:|---:|
| 512 | 0.0276 | 0.1562 |
| 2048 | 0.0398 | 0.2060 |
| 8192 | 0.3090 | 0.3497 |
| 32768 | 3.0323 | 0.9982 |

以上仅衡量索引选择，不能直接外推整模吞吐。其他设备和预算的交叉点可能不同。
