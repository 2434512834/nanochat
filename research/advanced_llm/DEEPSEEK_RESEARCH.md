# DeepSeek 从潜在缓存到共享索引

最适合本仓先做的对照是 **固定主干，只改变检索单位和索引训练目标**。MLA 降低每个历史位置的存储，DSA 限制每次主注意力选择的位置数，CSA2 再改变跨层复用边界。这三项可分别成功或失败。上游图文模型仅研究其文字路径。本次于 2026-12-23 UTC 静读公开源码、配置和论文，无本机同权重复训或性能结论。

## 版本与证据

| 技术、作者与日期 | 来源 | 核心原理与取舍 | 本地差距与建议 | 验证 |
|---|---|---|---|---|
| DeepSeek-AI，MLA，2024-05-07 | [DeepSeek-V2](https://arxiv.org/abs/2405.04434) | 共享低秩潜变量编码内容，分开缓存旋转分量。减少每位置缓存，增加投影和解码实现复杂度。 | [本地 MLA](../../nanochat/mla.py) 按宽度派生秩，缓存标志决定是否调用潜变量路径。先对比展开与吸收形式。 | 论文与本地静读 |
| DeepSeek-AI，MoE 与 MTP，2024-12-27 | [V3 报告](https://arxiv.org/abs/2412.19437)、[MLA 实码](https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/model.py#L396)、[权重配置](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/e815299b0bcbac849fa540c768ef21845365c9eb/config.json) | 分离共享和路由专家，在平衡负载时调整选择偏置，并研究并行预测后续 token。稀疏激活节省部分计算，分发和路由仍有成本。 | [本地专家](../../nanochat/training_routes/experts.py) 的偏置与辅助项独立，验证每次成功更新仅调一次偏置，检查跨 rank 一致性及失败回滚。 | 报告及推理源码，生产训练器未核 |
| DeepSeek-AI，DSA，2025-12-02 | [V3.2 正文](https://arxiv.org/html/2512.02556v1)、[配置](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/a7e62ac04ecb2c0a54d736dc46601c5606cf10a6/config.json)、[Indexer](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/a7e62ac04ecb2c0a54d736dc46601c5606cf10a6/inference/model.py#L435-L488) | 轻量索引为历史 token 打分，保留 Top-K 供 MLA，能减少候选但会漏检。 | [本地 DSA](../../nanochat/attention/dsa.py) 可选潜变量与索引复用，默认实现不能继承上游 FP8 或通信结论。先逐行比候选。 | 正式 HF 推理代码与论文，未混用 [Exp](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/87e509a2e5a100d221c97df52c6e8be7835f0057/inference/model.py#L435) |
| DeepSeek-AI，CED、CSA2，2026-10-16 HF 快照 | [V4.1-Flash 卡](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/README.md)、[配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json)、[发布的推理配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/config.json)、[注意力](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L614-L792) | 20 层因果编码器接 20 层解码器，解码器全局 KV 取自编码末态，局部滑窗和全局索引分别处理。复用省存储，层间依赖、回滚和错误传播更复杂。 | [本地 CSA2](../../nanochat/attention/csa2.py) 按层号模 3 在单次前向复用，使用四 token 分组和局部范围。先做单层、再做共享缓存计划。 | 卡、配置、源码互证。[技术报告](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/DeepSeek_V41_Tech_Report.pdf) 本轮未取到可读正文，未以其作为实证。 |

## 影响实现的具体差别

**V3.2。** 配置的 61 层、首 3 层 Dense、256 路由专家取 8 加 1 共享，与 V4.1 的 384 取 6 加 1 不同。V3.2 的 KV 秩 512，旋转分量 64。假设单样本、不分片、两项均 BF16，单层每位置为 `(512+64)×2=1152` 字节。还需索引 K、量化 scale 等，不能据此给出整机显存。模型的 YaRN 起点 4096、倍率 40、配置上限 163840，不能证明从初始化起训练该长度。

[正式 Indexer](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/a7e62ac04ecb2c0a54d736dc46601c5606cf10a6/inference/model.py#L466-L486) 有 64 个 128 维索引头，选择至多 2048 个 token。先旋转和量化，再由查询相关权重合并索引分数。参考实现从 rank 0 广播结果并断言一致。[后续代码](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/a7e62ac04ecb2c0a54d736dc46601c5606cf10a6/inference/model.py#L574-L606) 的预填充会先展开 K/V 算完整分数，再用索引建立密集掩码。单步解码把投影吸收到查询，但仍访问整个历史缓存后屏蔽。**选中 2048 个位置只表示数学支持集，不能证明 GPU 只读这 2048 项。** 对照 [Qwen4](QWEN_RESEARCH.md) 按四个 token 一组选择，预算相同也要另计尾部和块内无关 token。

[论文第 2 节](https://arxiv.org/html/2512.02556v1#S2) 先冻结主干，仅训练索引器拟合多头注意力聚合后归一化的目标分布。开启稀疏训练后在选中集合继续对齐。上游为继续预训练，直接移植到随机初始化的小模型缺少成熟教师。对照 [本地 IndexTeacher](../../nanochat/attention/indexer_loss.py) 的全支持与 selected_only，后者按头在选中集合重新归一化。保留按距离分桶的召回、保留概率质量和教师 KL。只报选中集合 KL 会掩盖已丢掉的证据。

**V4.1-Flash。** [推理参数](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/config.json#L26-L39) 的窗口为 128，KV 来源层 ID 为 2、8、14、20，额外索引来源为 24、28、32、36。ID 20 生成候选池，最多 2048 块、每块 8 项。进一步选 512 个压缩位置，不能将候选池大小当最终 Top-K。[源码默认值](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L94-L98) 写 64，本次权重配置为 512。两者须按实际加载优先级区分。[压缩缓存写入](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L740-L764) 先传旋转前潜变量给索引器，随后应用位置旋转，再进行量化处理。卡片的压缩存储数字依赖具体布局，不能当作此 Python 参考实现的物理驻留实测。配置还有 YaRN 65536 × 16，未获得从首步起使用百万长度训练的证据。

## 可失败的本地实验

1. 在同一短上下文模型固定权重，令预算覆盖所有历史，比较稠密基线、掩码实现和真实 gather 的 logits、损失、输入及参数梯度。再减小预算，分别记录被漏掉的必要证据和远距问答，不要求与全注意力输出相同。
2. 取文档首尾、并列分数、KV 未写页含 NaN、最后一个合法位置、跨块和跨文档为边界。复用时令前层索引明显失效，观察重排、请求取消、前缀分叉与回滚后是否只读当前来源。在不同 rank 引入缺失专家梯度，检查 collective 次序与同一步提交。
3. 在相同序列、硬件与目标精度下分别记录索引、主计算、缓存更新和通信时间，额外记录峰值显存、缓存字节、端到端有效 token/s、恢复后首步和下游准确率。[现有 DSA 测试](../../tests/test_dsa.py) 仅为复测入口，本轮未执行。
