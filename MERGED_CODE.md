# 重复实现与调用链

共 10 组，涉及 15 个生产模块。按同一行为原先的实现位置数减一计算，共消除 14 份重复实现。没有合并物理目录或取消模块入口。

| 组 | 原位置及调用者 | 现在的调用链 | 消除份数 | 保留的约束 |
|---|---|---|---:|---|
| 1 | `scripts/base_train.py`、`scripts/chat_sft.py` 各有一次反缩放及溢出决策 | 累积、归一化、可选回放混合完成后调用 `nanochat.common.unscale_and_check_overflow` | 1 | 逐设备原地 MAX，遍历所有标志。任一 Rank 溢出均跳过本次更新。各阶段控制重试、路由清理和计数。 |
| 2 | BASE 内两个精度分支各自采样并进入 profiler | 溢出分支退出后统一采样，再分别调用持续学习、scaler 或普通 optimizer | 1 | 每 100 步采样一次，scaler 更新仍在 profiler 区间外。 |
| 3 | SFT 内两个精度分支同样重复 | SFT 入口内保留一处采样和更新区间 | 1 | 每 10 步采样一次，scaler 更新仍在区间内。持续学习方法的默认 scaler 原本就是 None。 |
| 4 | BASE 和 SFT 各有 `max_across_ranks` | 训练统计和阶段计时绑定 `nanochat.training_routes.metric_reduction.max_across_ranks` 的设备和分布式开关 | 1 | 单进程原值返回。多进程仍使用 FP64 MAX。整数计数仍使用独立 SUM。 |
| 5 | BASE、`scripts/chat_rl.py`、`scripts/chat_sft_core.py` 各自广播主进程写入错误 | 阶段入口或原 SFT 函数转入 `nanochat.run_identity.record_run_event`，主进程调用 `RunRecorder.log` | 2 | 各阶段保留原错误文字。写入失败由所有 Rank 抛出，主进程保留原异常链。初始化、恢复和关闭流程未统一。 |
| 6 | BASE 保存与中断补评后各采集一次 RNG | `gather_checkpoint_rng` 分别在原边界调用，再交给 `save_checkpoint` 或 `finalize_base_checkpoint` | 1 | 每次重新采集 CPU 和本设备 CUDA 状态，保持 Rank 顺序及非主进程返回值。未复用之前的随机数快照。 |
| 7 | SFT 的 `ConversationPacker.state_dict` 和 `load_state_dict` 各列出 10 个布局字段 | 共享 `_packing_layout()` | 1 | 布局含数据量、Rank、进程数、行容量、批量、缓冲区、重复、种子、打包策略及区域版本。保留旧 best_fit 补全、身份和准入指纹及缓冲区检查。 |
| 8 | BASE GPU 配置、数值探针、优化预检和精度评测原有 4 份筛选逻辑 | `nanochat/gpu_profiles/fp8.py` 的 `eligible_linear` 供 `enable`、`scripts/fp8_preflight.py`、`scripts/fp8_numerics.py`、`scripts/optimization_preflight_worker.py`、`eval/precision_compare.py` 使用 | 3 | 预检本来就引用同一函数，未重复计数。只处理 Linear，双维均至少 128 并可被 16 整除。独立 Qwen 策略仍排除 lm_head。 |
| 9 | `eval/core_eval.py` 的 MC、schema 和 LM 各建一次上下文 | 三种渲染函数复用 `_prompt_context` | 2 | 题型模板、金标、分隔符、尾部空白和输出顺序不变。 |
| 10 | `eval/infer_bench.py` 和 `nanochat/attention_report.py` 读取包版本 | 推理基准和训练预检复用 `nanochat.attention_report.package_version` | 1 | 只在缺包时返回 None。无后端重试。 |

## 有意保持独立

- BASE 使用全窗口有效目标校正，SFT 有区域权重，RLVR 需要轨迹掩码和奖励。各自的 Loss、空监督窗口、学习率和终止策略保持独立。
- MID 由计划调度多个阶段。CPT、DPO 与蒸馏既有 `stage_train` 路由，也有单设备 `post_train` 路径。两者的准入和恢复协议不同。未合并这两套入口。
- AdamW 和 Muon 的状态、归约及更新顺序，SDPA、FA2、FA3、GDN、DSA 的内核与参考实现，KV 页管理和预取事件均保留。未用统一后端或统一转换覆盖这些差异。
- `eval.redirect` 维护旧导入的模块对象和 `python -m` 的执行行为。保留迁移脚本、旧检查点读取和评测兼容入口。
