# 长文档历史信息缺失

从 Parquet 原文到监督，BASE 使用 tokenizer 前加 BOS、按源记录建立 offset、将正文切为 T+1 并 shift。短文档放不下时等待后续位置，长文档按 offset 继续。续段重放的正文作为输入，对应标签掩为 -1。历史可见性在训练行与选配文档边界内计算。当前 BASE 默认隔离独立文档，所有 Dense GQA 层在同一已打包文档段内为完整因果注意力。Native RoPE 在行内连续，KV 推理按累计已处理位置继续。

设 o 是续段第一个未见正文 token 在 BOS 前缀序列中的索引，O 是实际重放正文数，F 是该段新正文目标数。未提供的正文历史 L = o−1−O；缺失历史 token-目标对为 L×F，受影响目标为 F（L>0）。上一轮指标 `omitted_history_tokens` 仍按段累计 L。多个续段的同一旧历史可被分别计入。此量不计未来因果遮挡、独立文档互相隔离或显式局部窗口限制。

| 数据量 | 计量 |
|---|---|
| 准入原文正文 | `source_body_tokens_accepted`，tokenize 后、FIM 变换前，不含前置 BOS。预取可先于实际消耗；未 tokenize 的拒收记录没有正文 token 总量。 |
| 训练总输入 / 正文输入 | `input_tokens` / `body_input_tokens`。后者排除真实段首 BOS 和 padding，包含重放；FIM 情况包含变换后的分隔序列。 |
| 唯一正文目标和有效监督 | `document_body_tokens` 对同一源记录出现周期内的新目标计数；`supervised_tokens` 还包括策略允许的跨段 BOS 标签。跨 epoch 会重新监督。 |
| 重复输入/监督 | `overlap_tokens` 为重放输入槽数。实际 loss mask 排除重放目标，五档定向用例验证重复监督为 0。统计不对相同文本内容做全语料去重。 |
| 丢弃和拒收 | `cropped_tokens` 和 `long_cropped_tokens` 观察实际 pack 裁剪，按配置拒绝整条另记 `rejected_rows_during_batch`。切窗缺历史与删除正文分别统计。 |
| 特殊位置与 padding | `packed_segment_bos_tokens` 为真实段首 BOS，padding 单列。`input_bos_tokens` 仍是原有 ID 计数，可能包含 padding 使用的 BOS ID。FIM 以普通 token 编码标记。 |
| 跨行及历史 | `continuation_chunks`、`omitted_history_tokens`、`omitted_history_token_target_pairs`、`targets_with_omitted_history`。 |

五档重叠在 T=1024、2600 正文 token 的真实 loader 测试中保留每个正文标签一次。能放进容量的完整文档保留原顺序。两个 Gloo rank 分别消费 1–13 与 14–21，合计唯一正文 21、正文输入 24、缺失历史 21、缺失对 54、受影响目标 11。双 rank 测的是数据分片及整数聚合，NCCL 验收另计。[双 rank 原始结果](../outputs/history_repair_01a2b4db/gloo_accounting.json)

[补丁位置和复现](BUG_FIX_REPORT.md) · [训练效果](CONTEXT_ABLATION_REPORT.md)
