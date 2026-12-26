# 第二轮研究基线

本轮从 969605f505095606950f5ed4fa35be52d92606be 的工作树快照启动，包含其他在途修复。HEAD、local-status、input_manifest.json、frozen、tokenizer 和 d32_formal.json 保存在 outputs/skill_transfer_v2_1226。冻结代码走纳米模型训练、监督位置选择、断点、重新加载和自由生成。主要风险包括条件泄漏、模板记忆、位置偏移、监督量不等、错误停止、跨任务遗忘、冻结后源文件变化。按题面、语义、同内容组、未见模板、不同长度和三个种子对照，另做断点损坏、指纹变更和逐张量续训检查。禁止覆盖历史权重。

## 追加数值修复前记录

flash_attention.py 原始 SHA-256 为 dcf6a98eb3cda170902007f7ece0f043a55baeffdf566149a62a3a3b0b6dbde2。默认 CUDA BF16 GQA 在种子 42、211 的增量或分块推理共 11 次选词差异，数学后端为零。调用链经过 Engine、GPT、AttentionBase、flash_attn_func 或 flash_attn_with_kvcache、_pytorch_attention 和 _sdpa_attention。拟限制在 CUDA BF16 的因果分组查询推理，统一注意力累加精度。检查滑窗、偏移、分块峰值、吞吐、原始张量类型、KV 写入、训练反传不变。用原始严格判据、独立随机种子和定向 pytest 复查。补丁独立于冻结主实验。DSA 另走真实 LCCC 含文档边界的单步反传、梯度及优化器统计。

## DSA 修复前追加记录

真实 LCCC 批次 abc7acc3… 的 BF16 全序列与逐块路径，梯度相差 0.208%，参数更新相差 6.805%，Muon 状态相差 8.564%。仅提高全序列注意力累加精度仍有 7.17% 的 Muon 状态差异，仅提高 Muon 精度仍有 6.74% 更新差异。两者同时处理才通过。原始 attention/dsa.py 为 1398fefd…，gpt.py 为 3ed7ef5a…。影响范围为确定性 CUDA BF16 DSA 全序列注意力及含 DSA 的确定性 CUDA BF16 Muon 优化器创建。风险是额外显存、吞吐下降、原精度检查点需要显式迁移。保留原精度校验，测试上下游前向、反向、梯度、更新、优化器、恢复、文档隔离和非 DSA 回归，禁止修改阈值或替换失败输入。

## Muon 扩展回归补充记录

nanochat/optim.py 工作树原哈希 cafafebb329447ae0d182ac21a77e226e952b3ee237dcb765f36c553dda10b4f，保留已有 CPU 梯度范数修复。CUDA FP32 SVD 对照独立执行通过，连续运行加载推理权重与优化器测试时首个用例极分解误差 0.00255475677，大于 0.00003。加载器会应用全局 matmul 策略。独立复现 TF32 并验证 _staged_fp32_update → _polar_batched 精度路由，保留 BF16 选项和所有既有阈值。检查正常返回与异常恢复上下文、分块尾部及原验证顺序，注意单进程多线程策略共享风险。
