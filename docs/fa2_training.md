# Base 训练的 FlashAttention 2 模式

在 WSL 的项目根目录使用 `python -m scripts.base_train`。以下选项追加到现有训练命令中。

| --fa2-mode | 前向 | 反向 | 运行方式 |
|---|---|---|---|
| full（默认） | 整段 FA2，独立文档使用变长 FA2 | 整段 | 兼容单卡默认 CUDA Graph，否则 torch.compile |
| chunked | 每段查询可访问完整历史 KV | 分段累积 | 兼容单卡默认 CUDA Graph，否则 torch.compile |
| merged-graph | 分段后合并输出和 softmax 统计量 | 一次整段 FA2 | CUDA Graphs |

新建 CUDA BF16/FP16 的 MHA、GQA、MLA 训练默认使用 FA2。显式指定的 `--attention-backend` 或环境变量 `NANOCHAT_TRAIN_ATTENTION_BACKEND` 优先。CPU、FP32 和使用专用稀疏或递归注意力的模型默认选择 SDPA 后端。已有训练从检查点继承模式和分段大小。

```bash
# 默认 GQA-2，保留独立文档边界
python -m scripts.base_train --attention gqa-2

# 以下两项仅适用于允许跨文档关注的连续文本
python -m scripts.base_train --attention gqa-2 --fa2-mode chunked --fa2-chunk-size 256 --no-independent-documents
python -m scripts.base_train --attention gqa-2 --fa2-mode merged-graph --fa2-chunk-size 256 --no-independent-documents
```

分段模式支持 MHA 和 GQA，要求 FA2、完整因果窗口 L。每段默认 256 个查询，末段可以更短。关闭文档隔离会改变独立样本拼接时的注意力范围。需要隔离时请保留 full。

merged-graph 使用 flash-attn 2.8.3 的内部接口，要求固定批次形状、头维度为 8 的倍数、非 FP8。MoE 需要满足单卡分组执行条件。前三个微批次正常训练并预热，之后捕获并重放前向和反向。优化器更新和数据加载在图外。该路径保留整段 Q/K/V，不保证降低显存。评估和带缓存解码沿用常规后端。
