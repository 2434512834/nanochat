# 粘贴材料的 Qwen4 文字 LLM 核查

范围：仅 Qwen4-35B-A3B 的文字主模型、文字训练与推理。参数规模、语料和预算不用于判断代码等价。官方依据为固定 revision `c93e56b88723044caa5fb44d752795e41f7a0cc8` 的 [模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B)及 Transformers 5.26.0 的 [文字模型源码](https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py)。本地依据是当前工作区，不是 GitHub `main` 的旧快照。

| 粘贴材料的判断 | 核查结果 | 证据边界 |
| --- | --- | --- |
| GQA、3 GDN + 1 QSA、四流、第二层 PLE、MoE/SwiGLU 已有实现 | 已确认本地 Qwen4 配置与官方公布的层顺序和模块形状相合 | `nanochat/gpt.py`、`nanochat/attention/`、`nanochat/residual.py`；官方同权重输出尚未验收 |
| GDN、QSA、PLE、残差仍需严格对齐 | 应改为“本地公式及路径已测，整模型同权重未证明” | 32 项 WSL Qwen4 相关测试通过；33 个官方分片头部/主文字键 shape、dtype 通过，权重值及逐层输出未测 |
| RMSNorm 细节待检查 | 已发现并定位 BF16 精度差异 | 官方先把零中心 Norm 权重升 FP32 再加 1；本地专用映射保留 FP32 scale。真实 QSA Norm 原语 0/1024 差异；提前 BF16 舍入有 290/1024 差异。GDN gated Norm 参考模式也按实测官方 cast 顺序修正，默认训练路径未改 |
| RoPE、GDN 状态缓存仍需验收 | 参数和本地缓存路径部分确认 | `theta=1e7`、partial dim 64 与官方文字配置一致；本地小模型整段/分块/逐 token 通过。官方同权重与 1M 长度未测 |
| Qwen4 使用 Muon 的具体分组及 NS 步数 | **无法由 Qwen4 官方公开资料确认** | 本地 `nanochat/optim.py` 有 Muon；本地 base 路径把 router/StreamGate 等放入 Muon。Qwen3.8 技术论文给出了不同的分组和 NS=8，但不能当成 Qwen4 配方，故不据此改正式训练默认值 |
| MTP 训练、草稿、验证、回滚未闭环 | 本地小模型功能已测，官方等价未测 | 本地 `nanochat/mtp_decode.py` 和测试覆盖拒绝回滚；官方 checkpoint 另有 31 个 `mtp.*` 键，尚未映射。HF 文字主体不加载独立 MTP 草稿头 |
| SFT/DPO/蒸馏/RLVR/长上下文训练 | 本地存在相关路线，无法确认与 Qwen4 训练配方相同 | 官方只公布预训练/后训练概况和一层多步 MTP；未公布对应损失权重、课程与优化器分组 |
| 官方分词器与训练 Token ID | **已确认不一致** | 本地 `nanochat/tokenizer.py` 训练 rustbpe 并把 `<|bos|>` 固定为 ID 256；官方文字配置的 BOS/EOS 为 248044。[独立门禁](/D:/Python/nanochat/outputs/qwen4_official_parity/tokenizer_id_alignment.json)实测 `FAIL`。官方模型卡还说明兼容 Jinja 模板即使文本相同也可能产生不同 Token ID。要训练可直接对照官方 checkpoint，须先用官方 tokenizer 及特定控制 Token 做逐 ID 验收 |
| KV/Prefix/Chunked Prefill、连续批处理 | 小模型功能与局部数值路径已测 | Qwen4 小模型 full/chunk/token 和连续批处理测试通过；无真实 Qwen4 长上下文吞吐或缓存规模验收 |
| FlashAttention、CUDA Graph、Compile、FP8 已达到 Qwen4 推理水平 | **证据不足** | 仓库有相关训练/外部 Qwen 路线，原生 GDN+QSA 文字推理的完整图回放、FP8 及 128K/1M 验收尚未取得 |

已实施且有直接证据的优化：严格主文字参数映射、官方真实 Norm BF16 舍入探针与专用 FP32 scale 映射、GDN gated Norm 参考模式 cast 顺序修正；正式训练默认计算图保持原样。新增量化转换探针对用户 Strata 文件的四流和索引器 4 个张量逐字节核对 **4/4 PASS**，并在相同转换权重下完成官方/本地四流模块的 BF16 输出对照（两项最大误差均 0）。它们都不算官方原始 BF16 整模型等价。当前确定应补的训练入口门禁是官方 tokenizer 的逐 ID 校验；Qwen4 未公开的优化器及 QSA 独立损失系数不能凭前代论文写入默认训练配方。

完整状态、六项自动门禁和 SHA256 见 [官方数值验收报告](qwen4_official_numerical_parity.md)。当前权重映射数值、逐层前向、Loss、梯度、QSA 训练目标及正式训练路径均为 `UNVERIFIED`。
