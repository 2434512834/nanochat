# 算法与独立参考

| 算法 | 对照 | 状态 |
| --- | --- | --- |
| Attention / GQA | FP64 gradcheck、显式 causal mask 和 KV 扩展 | PASS |
| RoPE | 独立复数逐对旋转与相对角度 | PASS |
| RMSNorm / SwiGLU | 逐元素 RMS 公式及显式矩阵计算 + sigmoid 的 CUDA FP64 前后向 | PASS |
| Cross-entropy / weighted | 手算 sum/(有效权重和)、mask 过滤、native / chunked / Liger 前后向 | PASS |
| Gradient accumulation | 加权大 batch 与多个 microbatch 的 optimizer 更新对照 | PASS |
| AdamW | decoupled decay 和矫正矩递推，另有恢复一致性 | PASS |
| Muon | BF16 CUDA 更新、参数分组和恢复契约 | PASS；独立正交多项式差分为 NOT TESTED |
| KV cache | 每位置全量与 cached decode、异长和 paged 未写位置掩码 | PASS |
| 原生 FlashAttention | 本机无法运行 FA2/FA3 原生 CUDA kernel | BLOCKED |

独立采样参考对 5 项概率使用 Python 双精度 exp、显式 sort、最短前缀和再归一化。每组 16,384 次 CUDA 抽样，三组 TV 距离为 0.0049874、0.0058389、0.0004084，所选 token 的 logp 最大差不超过 2.39×10⁻⁷。边界额外用 CPU/CUDA 验证并列 Top-K、Top-P 等号、极小正温度及含 -inf 的屏蔽项。


云端数学探针 round5-math.log 给出逐项残差。RMSNorm FP64 前向最大绝对差 4.44×10⁻¹⁶，输入及参数梯度最大差 8.88×10⁻¹⁶。SwiGLU 对应为 8.33×10⁻¹⁷ 和 6.66×10⁻¹⁶。fused AdamW 连续 5 步，最终参数与独立标量矩递推的最大差 2.38×10⁻⁷。
