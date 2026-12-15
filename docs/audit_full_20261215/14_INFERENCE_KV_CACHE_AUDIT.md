# 推理与 KV Cache 审计

`ContextPolicy` 检查产品上下文、RoPE、attention window 与 KV 容量。Engine 首次 prefill 后按新 Token 推进 cache，分别追踪每行完成原因、工具注入和采样标记。测试覆盖空 prompt、零生成、超限提示、EOS、贪心、Top-K、温度、平局、非有限 logits、批量复制与 cache reset。

BUG-003 修复了极高温下有限 logits 的错误概率归零。CPU 与 CUDA 路径均与参考值一致。

真实 SFT 检查点的 cached decode 与每步完整重算对照比较 logits、argmax、位置和 K/V 内容。批量、模型 GQA 与短/长提示的技术评测见 [17_ACCEPTANCE_REPORT.md](17_ACCEPTANCE_REPORT.md)。微步训练的中文输出与训练能力分别记录。
