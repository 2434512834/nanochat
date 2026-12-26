# 全链路审计 · 2026-12-15

查询时本地 main 和远端 github/main 均为 29926fc1173022a956be326baefac6c94296e080。工作树包含未提交修改且审计期间继续变化。review.sha256 标识收尾复核源码，metrics.json 标识 CUDA 实测源码。结论按复核时点记录。

**当前确认 1 项缺陷，P0 0、P1 0、P2 1、P3 0。** SFT 极小正 warmup 比例可产生超峰值或无穷学习率。默认 0 不触发。已测范围未见阻断默认训练或推理的问题。短程续训证据较强，仍缺正式规模质量和长期稳定性证据。

## 调用链与边界

1. scripts/tok_train.py 采样训练分片，RustBPETokenizer 调 RustBPE 训练，tiktoken 执行普通文本和批量编码。快照校验合并表、特殊 ID 和 BOS，checkpoint_manager 绑定指纹。中英、数字、空格、标点和 emoji 往返及 ID 边界实测通过。词表实得 294，模型配置使用实得值，填充后的投影裁回有效词表。仅含两个空格和空串的训练输入仍得到 266 个 ID，纯空白按当前策略计入统计，不能和零字符混同。建议监控空白占比及实际词表。未更改采样策略。
2. scripts/base_train.py → dataloader 的 BOS best-fit 生成器 → Parquet 或 token_cache_reader → GPT.forward → MuonAdamW。此路径自管缓冲和预取，不直接适用标准 DataLoader worker 参数。检查 split 清单、文档边界、位置重置、标签移位和预取状态。未核对完整生产语料重复率。
3. gpt.py 投影 Q 为 4 头、K/V 为 2 头，每头 64，融合 value embedding、RoPE、QK 归一化与缩放。flash_attention.py 按窗口和文档约束调用 SDPA，残差后 FFN 走 ReLU² 或 SiLU 门乘 value。检查稀疏与稠密交叉熵。实测选 ReLU²。
4. chat_sft.py 载入 Base 与 tokenizer，chat_protocol 渲染完整回答，ConversationPacker 装箱并掩蔽 padding，有限轮次由 sft_admission 预计算准入结果，固定步模式按更新计数。检查默认与旧断点分支。
5. checkpoint_manager 保存按 rank 分片，在锁内暂存并最后发布元数据，读取时校验清单。Base 重放首个未消费批次，SFT 保存各 rank 数据与随机状态，恢复配置、优化器、调度进度及适用的 scaler。engine.py 单次 prefill 后按预算缓存生成。

## 报告索引

[缺陷](bug_report.md) · [配置](training_config_audit.md) · [数值](numerical_stability_report.md) · [性能](../../实验报告/专项测试/performance_report.md) · [推理](inference_report.md) · [修复方案](fix_plan.md) · [验收与限制](acceptance.md)
