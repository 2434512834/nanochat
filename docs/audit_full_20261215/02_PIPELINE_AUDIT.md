# 全链路与历史缺陷复核

| 历史问题 | 当前代码路径 | 当前验证 |
| --- | --- | --- |
| Smear/Backout 绕过批量学习率配置 | GPT 使用 `scalar_lr * 0.4`，Base 记录真实各组峰值，旧断点保留已保存策略 | 见优化器、学习率和恢复回归 |
| 有限 Epoch 把拒绝行计入 LR 分母 | `sft_admission` 生成可信准入预算，SFT 使用已接收样本数 | 历史准入与复用用例独立执行 |
| 每次验证重复检查整套 Token 缓存 | 验证复用绑定文件身份，内容或成员变化失效 | 见完整数据与 Token cache 回归 |
| 大 row-group 逐文档重解码来源字段 | loader 缓存 Arrow 列，大组采用临时 IPC | 见 loader 回归。云端性能只报告真实测量 |
| 空语料发布 tokenizer | `tok_train` 先检查实际抽样流 | 见 tokenizer 溯源回归 |
| 贪心采样额外排序 | 零温度有限值检查后直接 argmax | 见引擎测试。新的极高温问题为 BUG-003 |
| SFT EOS 扫描所有位置 | `evaluate_sft_metrics` 只扫描停止目标位置 | 见 loss_eval 回归 |
| SFT 极小 warmup 越过峰值 | 学习率分子封顶，保存策略版本 | 独立运行历史测试 `docs/audit_20261215/test_audit.py` |
| Base 终点恢复漏评测，离线恢复错误预检 | 终点补评估及原子完成标记，恢复先继承已存配置 | 见 Base 入口和恢复回归 |
| HumanEval 提前退出误判，CORE 限量破坏 few-shot | 既有完成状态判断和独立候选池 | 见任务与 CORE 回归 |
| 短提示推理基准断言，滑窗计算量漏当前 Token | `infer_bench` 按实际编码构造输入，公式用 `left+1` | 见推理基准及模型测试 |
| 极小/极大温度得到 NaN | 既有 FP64 路径保留。新发现有限 FP32 logit 的中心化溢出 | BUG-003 另有 CPU/CUDA 回归 |

历史文档的测试数字对应历史快照。当前数字以 [06_TEST_RESULTS.md](06_TEST_RESULTS.md) 为准。数据划分、训练、Checkpoint、推理及长上下文的验收范围见 [17_ACCEPTANCE_REPORT.md](17_ACCEPTANCE_REPORT.md)。
