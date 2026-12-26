# 本地 Strata 量化模型与 nanochat Qwen4 文字架构核对

范围：仅 `Qwen4-35B-A3B` 的主文字解码器。对比对象为用户本地 Strata Compact-v3、PLE-Q4 文件头，固定的官方 Qwen4 配置，以及 nanochat 按官方配置在 meta device 构造的模型。文件身份和 SHA256 见 `outputs/qwen4_official_parity/quantized_asset_audit.json`。逐项机器报告见 `outputs/qwen4_official_parity/local_int8_architecture.json`。

## 结果

**主文字架构核对 PASS：94/94。** 包括 40 层逐层张量名称和形状、官方与量化文件的结构字段，以及 nanochat 实际构造的模块位置和 PLE 哈希常量。本地量化文件与官方配置的 40 层、30 GDN + 10 QSA、四流 Hyper-Connections、MoE、共享专家和第二层 PLE 布局一致；nanochat 可以按这些结构参数构造对应文字主模型。此结论是结构检查，不是全量量化张量映射或前向数值等价。

| 项目 | 本地量化文件头 | 官方配置 / nanochat 对应配置 |
| --- | --- | --- |
| 主模型 | 40 层、宽 2048、16 查询头、2 KV 头、最大长度 1,048,576 | 一致 |
| 层序 | 每 4 层第 4 层 QSA，其余 GDN | 30 GDN + 10 QSA，逐层一致 |
| GDN | key 16×128、value 32×128、状态宽 128、卷积核 4 | 一致；投影在文件中部分融合 |
| QSA | 头宽 256、索引 4×128、组压缩 4、预算 2048、RoPE 维度 64、基数 10,000,000 | 一致；文件中 Q/Gate 投影融合 |
| Hyper-Connections | 4 流、低秩 256；每层注意力和 FFN 各有门控张量 | 一致 |
| MoE | 256 专家、每 token 选 8、专家宽 512、共享专家宽 512 | 一致；文件专家权重另经量化打包 |
| PLE | 第 2 层、二元/三元、每阶 8 头、卷积核 4、EOS ID 248044 | 一致；量化表只存 160,003,086 个可用行，官方 BF16 表按 512 对齐为 160,003,584 行，多出的 498 行是填充 |
| Embedding / LM Head | 分离张量，词表 248,320 | 一致 |

本地 Strata 文件不是全部 INT8：Compact GGUF 文件头包含 **573 个 Q8_0、120 个 Q4_K、325 个 F32、3 个 BF16 张量**；PLE sidecar 是 **IQ4_NL**。先前对 4 个选定张量的转换检查逐字节通过，官方与本地的四流模块在相同量化来源权重下输出最大绝对误差为 0。这些只支持对应模块的局部结论。

## 已确认的训练与验收边界

- `docs/数据与中文能力/text_profiles.md` 的训练命令只是缩小版示例：4 专家、top-2、4096 个 PLE 基础桶，不能视为官方 256 专家、top-8、1000 万基础桶的配置。默认训练路径也未自动切换到官方 tokenizer。
- 本地训练 tokenizer 的 `<|bos|>` ID 与官方控制 Token ID 不一致；现有 `tokenizer_id_alignment.json` 门禁为 FAIL。直接使用官方权重或数据时必须统一 tokenizer、控制 Token 和 EOS 边界。
- 本地 Strata 主文件头没有提供独立的 `mtp.*` 文字草稿头；本次仅检验主文字解码器，MTP 未验证。
- 量化权重并非官方 BF16 原值；全模型张量值映射、逐层 Hidden States、Logits、Loss、梯度仍为 UNVERIFIED。`qwen4_official_parity_gate.py` 的官方同权重门禁不能因本次结构 PASS 而改成 PASS。

## 本次修正

`scripts/qwen4_weight_mapping_gate.py` 构造官方参考配置时现传入 `eos_token_id=248044` 作为本地 PLE 的 `ngram_eos_id`。此前该字段为 `None`，跨 EOS 的二元/三元哈希会不同。修正仅作用于参考模型构造，不更改正式训练默认路径。
