# 当前工作树回归记录

所有本轮训练和测试都在 WSL 中从 `/mnt/d/Python/nanochat` 导入代码。未使用前轮固定源码副本代替本轮运行。Git HEAD 为 `1b6b0b7f9afc092e59b9b4f7bb98b31a03645d91`。工作树有并行变更，具体运行按当时实际的入口和模型文件指纹区分。

与前轮固定副本相比，BASE、SFT、CLI、GPT、loader、BPB 与 FlashAttention 桥接文件的内容哈希已发生变化。Engine、连续批处理、checkpoint 保存与恢复入口、Dense 注意力文件在抽查时字节一致。[逐文件指纹](../outputs/history_repair_01a2b4db/current/prior-snapshot-comparison.json)

分批补跑的后续源码指纹与定向验收指纹不同。归档范围内有 14 个文件变化，包括 Muon 编译调度、参考注意力及若干数据 reader。补跑中的 DPO 奖励试验在归档阶段被拒绝，单项重跑也复现源码变化错误。不能将两轮拼成一个固定版本的全仓 PASS。[后续源码指纹](../outputs/history_repair_01a2b4db/current/source-after-split-gate.json) · [DPO 单项复现](../outputs/history_repair_01a2b4db/reward_check.log)

| 运行 | 结果 |
|---|---|
| 改动前数据/FA2/高基数部分 RoPE/原生 RoPE/KV | 94 通过、1 跳过。跳过的用例要求提供 ModelScope LongBench JSONL。 |
| 首轮真实 BASE/SFT/Engine/Checkpoint | 288 通过、1 失败。失败为启动归档期间源码变化。 |
| 数据、边界、后端扩展回归 | 218 通过、2 跳过、1 失败。原有 BOS-only 业务契约检出本次早期拒收做法的问题，拒收已撤回。 |
| 最终数据、边界、真实 BASE 统计 | 74 通过。含 BOS-only、五档重叠、真实 BASE 日志和 checkpoint。 |
| 最新默认接口、FA2/SDPA、RoPE、KV、Engine 与连续批处理 | 308 通过、2 跳过。跳过分别为 FA3 不支持的 FP16 组合，以及缺少外部 LongBench 输入文件。 |
| 双 CPU Gloo rank | 通过。文档分片唯一，指标整数聚合与手算一致。 |
| 全仓首段 | 用本地缓存补齐 jsonschema、ijson 和 openpyxl 后收集到 6931 项。全仓离线运行在第 5 项失败触发门禁停止，计 3072 通过、23 跳过、5 失败。两项 FA3 自动回退 mock 只对本身取消 `HF_HUB_OFFLINE` 后通过，离线策略对选中的候选缺失保留错误。AdamW 继承用例原先在源码归档校验处失败，当前树单独复验 1 通过。两个 CUDA Graph 调用签名失败在新进程读取最新工作树后，相关三种 Graph 累积组合均通过。 |
| 全仓余量 | 继续执行后续 277 个测试文件。源码漂移和归档拒绝在 DPO 与 SFT 进程复测中重复出现，已停止跨版本拼接的补跑。停止时进度记录含 1137 个通过符、41 个跳过符和 1 个失败符，剩余用例未完成。本段没有终态 pytest 汇总。 |

[源文件、Git 差异及导入路径](../outputs/history_repair_01a2b4db/current/source-final.json) · [74 项定向日志](../outputs/history_repair_01a2b4db/final_focused.log) · [308 项定向日志](../outputs/history_repair_01a2b4db/newest_core_retry.log) · [全仓门禁日志](../outputs/history_repair_01a2b4db/current_full_with_deps.log) · [余量进度](../outputs/history_repair_01a2b4db/current_remaining.log) · [AdamW 单项复验](../outputs/history_repair_01a2b4db/matrix_adamw.log) · [MoE Graph 复验](../outputs/history_repair_01a2b4db/moe_graph_current.log)
