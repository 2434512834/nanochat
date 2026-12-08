# 全链路审计摘要

基线为本地及 GitHub main 的 `7b4d1b3`。云端复用已取得的 LCCC-base 和 13,000 词 RustBPE，设备为 RTX 5060 Ti，环境为 Python 3.11、PyTorch 2.9.1+cu128。

本轮发现并修复 5 项，P0 两项、P1 三项。最高风险来自训练数据的 CUDA H2D 竞态，第一批 CUDA 输入与标签实测被第二批覆盖。另一项训练风险是 CUDA allocator 在消费者仍需读取时复用了队列张量。三项 P1 涉及对话评测可生成窗口、输出目录隔离和 checkpoint/样本身份。

调用链从真实代码核对。入口清单沿用 [上一轮入口扫描](../../audit/full-project-audit/SCRIPT_COVERAGE.md)，状态由本轮复测更新。

- BASE/MID/SFT/PRM/RM/DPO/RL 各自解析配置，加载 tokenizer、训练数据和 checkpoint，再通过 GPT 或对应任务模型前向、loss、梯度更新及保存。
- BASE 的关键数据链从 Parquet row group 到分词、packing、复用缓冲和异步队列，同一条路径进入训练和 BPB。
- 推理从 checkpoint 认证加载进入 ChatSession、Engine 或连续批处理、KV Cache、UTF-8 解码及 HTTP/CLI 输出。
- 独立评测从已绑定模型和样本进入真实生成或 NLL/字节统计，输出机器可读报告。

本轮通过范围限定于测试和单卡真实小样本。正式全量训练准入见 [最终报告](FINAL_REPORT.md)。
