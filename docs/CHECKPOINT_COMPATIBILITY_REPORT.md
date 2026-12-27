# BASE 与 SFT 当前格式续训

按用户最新要求，旧隔离或位置重置 checkpoint 的迁移、旧参数兼容和旧统计回填均在本轮范围之外。新的数据和指标仍通过现有游标、每 rank 状态、优化器及 RNG 序列化保存，缺失历史的新增字段随原有成功更新累计字典保存。本轮比较从同一代码及完整新 checkpoint 启动的轨迹。

执行路径为实际工作树中的 `scripts.base_train` / `scripts.chat_sft` → checkpoint save/load → 下一批回放。验证脚本用仓库现有进程夹具分别做连续 4 步对 2+2、连续 10 步对 5+5。BASE 梯度累积 2 和 4，SFT 为 1 和 2。BASE 比较每步 Loss、监督量、学习率、输入、梯度、权重、优化器、数据游标、累积历史统计和 RNG。SFT 比较每步监督与损失轨迹、权重、优化器、rank 状态、配置及适用的 scaler。

| 精度 | BASE 4 / 10 | SFT 4 / 10 |
|---|---|---|
| CPU FP32 | PASS / PASS | PASS / PASS |
| CUDA BF16 确定性 eager | PASS / PASS | PASS / PASS |
| CUDA FP16 确定性 eager | PASS / PASS | PASS / PASS |

CPU FP32 SFT 10 步先后遇到 launcher 并行编辑和 WSL ENOMEM，单独重试逐位通过。CUDA FP16 BASE 4 步首次中途进程超时，单独重试逐位通过。 [FP32 基线](../outputs/history_repair_01a2b4db/resume.jsonl) · [FP32 SFT 10 步重试](../outputs/history_repair_01a2b4db/resume-float32-sft-10.jsonl) · [BF16 矩阵](../outputs/history_repair_01a2b4db/resume-bfloat16.jsonl) · [FP16 矩阵](../outputs/history_repair_01a2b4db/resume-float16.jsonl) · [FP16 BASE 4 步重试](../outputs/history_repair_01a2b4db/resume-float16-base-4.jsonl)

并行源码改动期间，BASE 和 SFT 的运行身份保护会拒绝归档过程中变化的源码和 launcher。这类尝试单独保留日志，续训轨迹通过只以可完成的进程对照为准。单卡验证不覆盖 NCCL、跨 rank checkpoint 和 CUDA Graph 续训。

后续检测到 Muon 编译与数据模块变化后重跑当前 BASE/SFT。BASE 4 对 2+2 又通过。SFT 采样配方复验触发源码归档一致性保护，该轮没有进入训练轨迹比较。上表是各实际工作树运行完成时的证据。[并行变化后的复核日志](../outputs/history_repair_01a2b4db/post_drift_replay.log)

[进程级矩阵脚本](../outputs/history_repair_01a2b4db/resume_matrix.py) · [运行证据目录](../outputs/history_repair_01a2b4db/)
