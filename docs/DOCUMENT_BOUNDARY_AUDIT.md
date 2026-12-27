# 文档和对话边界审计

| 发现及代码位置 | 默认、影响及信息损失 | 修复方向和测试 |
|---|---|---|
| BASE 连续打包，`dataloader.py:1263–1279, 1337–1386` | 审计时工作树默认。行中多文档可互相提供因果历史；前文尾部会预测下一段 BOS。BOS 转移代表人工打包顺序，BPB 用 byte length 0 排除特殊目标，训练仍优化这个位置。 | 隔离方案应保持 BOS 掩码，或独立配置仅掩码 BOS 后另做对照。A/B 和 C/D 报告有效监督差。 |
| BASE 独立文档，`dataloader.py:1353–1386`、`gpt.py:975–1008,1053–1059` | 提交版 BASE 默认。每行由 0 开始递增编号，每段一个 ID，尾部 padding=-1；模型通过相邻 ID 差判定每个连续区间。Attention、Smear、ngram/PLE 使用边界。前文完全不可见；同段真实目标保留。 | 保留保护。隔离测试覆盖 padding、跨文档 BOS、批行与恢复重放。 |
| 长文档续块，`dataloader.py:1281–1334` | 默认切分跨行长文档。短文档不足剩余槽位时推迟到下一行。默认每续块生成 BOS，放弃旧历史，但正文目标可在完整遍历中各出现一次；目标处理见截断报告。 | 补上历史损失统计。检查 fair/legacy packing、重叠、长文档尾部、分布式状态。 |
| SFT 打包，`chat_sft.py:962–1049,1229,2261–2270`、`chat_sft_core.py:629–701` | 样本按整段对话分配行，ID 按入批样本编号。shift 后只监督助手相关区段，padding、用户、下一样本开始位置屏蔽。默认同一行前面其他会话可影响后面回答的隐状态；同一会话的多轮在保留前缀内连续。 | 保留完整性和目标掩码；生产选配恢复需同时覆盖训练和验证。SFT packer / rendered split 定向测试。 |
| SFT 超长，`chat_protocol.py:335–345`、`chat_sft.py:966–990` | 保留最后一个在 cap 内闭合的 assistant turn 为止的前缀。后续轮次及其监督会丢失。推理任务、指定能力集遇裁剪时拒收整条，冻结 Agent 轨迹超长报错。 | 保留完整回答约束，并按数据源记录裁剪覆盖。暂无真实语料证据支持把后半段拆成无历史样本。 |
| MID/CPT，`training_routes/encoding.py:26–57`、`context_extension.py:37–53` | 独立的滑动训练数据切窗。续窗输入含一个前驱并可保留额外重叠，重放 label 为 -100。跨 split overlap 检查位于 `training_routes/overlap.py:75`，属于数据泄漏保护。 | 保留文档/验证保护。此轮没有完整 MID/CPT 训练。 |
| RL rollout，`scripts/chat_rl_rollout.py:32–53`、`scripts/chat_rl_diagnostics.py:137–141` | 经 Engine 受请求生成长度和模型上下文约束。长度达到上限的采样按截断标记，轨迹校验禁止伪造终止 token。 | 保留生成预算与轨迹校验。未运行完整 RL 训练。 |

训练掩码和数据 split 隔离各自独立。预训练和 SFT 的 resume 风险见 [架构分段审计](ARCHITECTURE_SEGMENT_AUDIT.md)，测试结果见 [架构消融报告](ARCHITECTURE_ABLATION_REPORT.md)。
