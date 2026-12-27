# 上下文截断审计

| 入口与代码位置 | 历史界限 / 是否默认 / 信息损失 | 修复与验收 |
|---|---|---|
| BASE 长文档，`dataloader.py:1281–1386` | 一行容量 T+1 含 shift 目标。续块首个未见 token 的文档零基索引为 o（0 是初始 BOS）。实际重放 O = min(配置 overlap, o−1)，可见 O 个前文正文，省略 o−1−O 个正文历史。默认 O=0。其余序列内目标再获得当前块已读正文。 | 记录省略历史累计及受影响目标数。0/非零 overlap、checkpoint 重放及 A/E 对照。 |
| BASE 可选数据上限、FIM，`dataloader.py:781–799,1011–1073` | 字符与 token 上限是准入条件，超限会按策略拒绝或跳过。FIM 选配会改写 token 顺序并受对应的序列容量约束。 | 保留显式策略。当前对照未启用。 |
| SFT，`chat_protocol.py:324–345`、`chat_sft.py:962–990` | 默认 cap 与 checkpoint 上下文绑定；超长丢弃完整回复边界之后的后缀，部分数据要求整例。 | 保留并记录 dropped counts。验证见边界报告。 |
| 生成和评分，`context_policy.py:47–96,125–187`、`engine.py:468–520` | Prompt、请求长度和已处理位置有硬上限；预测最后一个 token 仅需处理到总长度减一，具体接口额外校验 cache、最终 full 层窗口和容量。普通请求超限拒绝。直接低层 GPT forward 以物理 RoPE 为壁垒，超过训练长度时仍受当前 W 可见范围限制。 | 已有策略保留。长上下文须同时验证注意力窗口、RoPE 及 Cache。 |
| Dense KV，`engine.py:112–201`、`flash_attention.py:648–697` | KV 写入累积的绝对位置，只读已写入且窗口允许的键。full 默认请求内不丢前缀。SWA 可以裁剪读取范围；存在历史张量不代表这些键可见。空间超过容量时报错。 | KV Cache / 短窗一致性定向测试。 |
| 可选 paged/quantized cache，`attention/qsa_cache.py:38–86`、`quantization/cache.py:121–156,223–288` | 分页负责地址和分配；QSA 可见性仍由选择预算决定；量化降低表示精度，扩容路径保留所复制前缀。 | 与 Dense 原生比较分开。未经本次端到端验收。 |
| Chunked prefill，`engine.py:598–632`、`continuous_batch.py:267–306`、`gpt.py:914–974,1053–1070` | 计算块共享 KV。位置累计，Smear 带前块最后 embedding；同一请求在 Dense full 窗内保留前缀。每块无需投影所有 logits。 | 全序列与分块、单 token 续写对照。 |
| Prefix cache / 历史对话，`engine.py:379–451`、`chat_protocol.py:271–321`、`scripts/chat_cli.py:315–352` | 缓存淘汰作用于可重算快照；活跃请求已有的上下文由自己的 cache 保持。对话入口追加序列并检查预算，过长从请求边界报错。显式通用 render 可截 raw prefix。 | 保留预算与模型版本校验。 |

统计描述一个训练行内直接缺失的正文历史。启用 FIM 时按变换后的 token 顺序统计。恢复重叠不能找回更老部分，也不能让跨训练步骤的两个行共享 KV。扩大 T 或调整分窗和语料长度预算必须另行验证。固定源码上的 BASE overlap 回归验证了 checkpoint 和最终更新日志中的计数分别为 36 与 18。结果见 [架构消融报告](ARCHITECTURE_ABLATION_REPORT.md)。
