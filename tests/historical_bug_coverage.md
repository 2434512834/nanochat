# 历史 BUG 测试对照

按用户提供的三张表和末尾两项非确定性风险编号，共 102 项。此表记录当前可定位的测试与缺口。已有表示找到了对应断言，部分表示证据只适用于列出的路径，实验表示需要硬件或基准，未定位入口表示未找到与原问题匹配的实现。表中不引用附件中的其他内容。

| 编号 | 覆盖状态 | 测试文件 | 实际断言或剩余缺口 |
| --- | --- | --- | --- |
| 1–2 | 已有 | `test_stage_prefetch.py` | CUDA 两槽传输、独立消费流、批次顺序 |
| 3 | 部分 | `test_optimizer_gradient_policy.py` | CUDA 范数与非有限梯度、更新前拒绝。有限梯度导致平方溢出的不同更新策略仍需分路径核对 |
| 4 | 新增 | `test_base_four_step_resume.py` | 真实 BASE 两微批全空窗口不调用优化器、不提交更新或 Checkpoint |
| 5 | 部分加强 | `test_raw_logits_precision.py`、`test_base_four_step_resume.py`、`test_sft_loss_accumulation.py` | 真实 BASE、SFT 两个有限微批的累计 Loss 超过 FP32 上限仍可提交。SFT 另覆盖区域加权，MID 仍需独立注入。 |
| 6 | 已有 | `test_loss_eval.py` | BPB 区分遮蔽和计分位置的 NaN |
| 7 | 新增 | `test_loss_eval.py` | 单批归约和跨批累加分别超过 FP32 上限 |
| 8 | 已有 | `test_moe_router_updates.py` | 极大 Router logits 的加权 Z-Loss 使用高精度参考并比较梯度 |
| 9–10 | 新增 | `test_training_fairness.py` | 有限权重总和溢出及正权重失去区间时拒绝，采样状态不推进 |
| 11 | 部分 | `test_training_fairness.py` | 当前整数索引的边界和遍历已有覆盖。未找到原浮点采样器临界舍入的等价入口 |
| 12 | 已有 | `test_lr_policy.py` | 真实 SFT 在关闭周期评测时保存中途步骤并继续恢复 |
| 13 | 已有 | `test_training_config.py` | 预算步数向下取整，BASE 轨迹另有实际 Token 对账 |
| 14 | 已确认 | `test_engine.py` | 按本次确认的契约保留截断值的全部并列候选 |
| 15–16 | 已有 | `test_nucleus_sampling.py`、`test_engine.py` | Top-P 阈值和低温度数值检查 |
| 17–18 | 部分 | `test_context_policy.py`、`test_kv_cache_gpt.py` | 通用最后可生成 Token 有用例。BASE 诊断及对话评测各自的历史入口仍需核对 |
| 19 | 部分 | `test_chat_eval_report.py`、`test_audit.py` | 同名链接和审计输出路径有保护回归。未重现评测 JSON 经递归语料扫描的整条链 |
| 20–21 | 已有 | `test_chat_eval_report.py`、`test_dataset.py` | 报告实验来源分离、验证文件同尺寸内容变化触发身份差异 |
| 22 | 新增 | `test_release_and_blind.py` | 当前语料发布 CLI 接受仓库外的合法 `../` 输入和输出，并验证来源指纹 |
| 23–24 | 已有 | `test_lccc_isolation.py`、`test_sft_trajectory.py` | 失败不发布及跨拆分隔离回归 |
| 25 | 部分 | `test_training_config.py`、`test_training_operations.py` | BASE 恢复缩写和参数绑定有覆盖。规模实验额外参数入口仍需核对 |
| 26 | 新增 | `test_training_launchers.py` | 即使实际 FLOPs 已达预算的 99% 且结束日志声称完成，未达计划步数仍不能登记为完成 |
| 27 | 已有 | `test_training_launchers.py` | 两个启动脚本覆盖单卡、可见设备数、显式覆盖与非法值。隐藏 CUDA 后使用训练解释器实测默认一个进程。 |
| 28–29 | 新增/已有 | `test_continuous_batch.py` | 实际 HTTP 入口拒绝重复键和非有限生成预算，随后仍能生成 |
| 30 | 未定位入口 | — | 当前 chat_serve 是文本 NDJSON。未找到附件所述结构化输出与 422 契约入口 |
| 31 | 部分 | `test_bench_efficiency.py`、`test_optimization_audit_regressions.py` | 多步更新、梯度等价及参数载入检查。缺少原始副本梯度错配注入 |
| 32 | 部分 | `test_optimizer_gradient_policy.py`、`test_training_stability.py` | 混合精度 CUDA 梯度和 Gloo 溢出同步。缺原低精度集合通信同号极值案例 |
| 33 | 加强 | `test_inference_weights.py` | BF16/FP16 推理直接统计多次 forward 的线性层权重复制，并用未常驻权重的路径作探针阳性对照 |
| 34 | 实验 | `test_bench_efficiency.py` | 已有数值和成本基准；固定数据与设备的吞吐、显存、时间需跑 A/B |
| 35 | 审查 | — | 代码质量与冗余需按具体实现审查，无法用单一通过条件覆盖 |
| 36–38 | 部分 | `test_sparse_lm_head.py`、`test_loss_eval.py` | LM Head 梯度对照、BPB 非连续张量和双 Rank 聚合。原 LM Head NaN 触发输入和输入槽位报告断言仍需核对 |
| 39 | 已有 | `test_training_config.py`、`test_sft_early_stopping.py`、`test_base_four_step_resume.py` | 学习率端点、停止判定与续训轨迹 |
| 40 | 新增/已有 | `test_distributed_plan_recovery.py`、`test_release_and_blind.py` | 真实 Linux 无覆盖提交竞态和并发数据发布 |
| 41–42 | 部分 | `test_stage_input_integrity.py`、`test_advanced_architecture.py` | 非法训练记录和产物声明有邻近用例。未确认旧 sft_options 列表或 work 父子冲突的精确用例 |
| 43 | 已有 | `test_checkpoint_manager.py`、`test_checkpoint_faults.py` | 中途失败可重试、未提交张量不能被当成可恢复断点 |
| 44 | 部分 | `test_sdpa_window.py` | 当前连续 KV 的 SDPA 仅向内核传可见并集。未找到 Paged SDPA 实现 |
| 45–46 | 未定位入口 | — | 当前主推理代码未定位共享页池、局部页回收或写时复制事务 |
| 47 | 已有 | `test_sdpa_window.py` | 无效位置预填 NaN/Inf，CPU/CUDA 输出与可见范围参考一致 |
| 48 | 新增 | `test_continuous_batch.py` | 空闲 worker 阻塞等待，不调用调度器 tick |
| 49 | 部分 | `test_bench_efficiency.py` | GQA 头布局和值维度有验证。原性能基准的权重和梯度三路拆分仍需对照 |
| 50 | 已有 | `test_gate_ablation.py`、`test_moe_benchmark.py` | 初始状态、数据、种子和真实对照匹配 |
| 51–52 | 部分 | `test_stage_training.py`、`test_checkpoint_faults.py` | 当前阶段续训与 BASE 目标归一化契约已有测试。未定位旧 MID 参数切换入口及旧归一化标记 |
| 53–54 | 部分 | `test_completion_training.py`、`test_stage_input_integrity.py`、`test_group_advantages.py` | 有掩码、非有限奖励和更新前拒绝回归。未确认历史 RLVR 掩码 NaN/Inf 对 KL 各实现的注入 |
| 55–58 | 已有 | `test_chat_eval_report.py`、`test_attention_fallback.py`、`test_kv_cache_gpt.py`、`test_tokenizer.py` | 候选数量、后端选择、前向容量及孤立代理项 |
| 59 | 新增 | `test_offline_preflight.py` | 模拟 HF Range 响应中断，验证持久偏移、完整临时分片复用和内容摘要 |
| 60 | 部分 | `test_qwen_optimizations.py`、`test_probe_native_context.py` | 单 Token INT8 投影与上下文探针分别有测试，缺少两者组合的部署入口测试 |
| 61 | 部分 | `test_training_stability.py`、`test_reasoning_weighted_distributed.py` | FP16 溢出处理及全局 Token 加权各有测试，缺少 SFT 实际缩放顺序的极值反例 |
| 62 | 已有 | `test_sft_early_stopping.py` | 真实入口预算耗尽后终评不消耗耐心 |
| 63–66 | 部分 | `test_reasoning_protocol.py`、`test_advanced_reasoning.py` | 结构化格式与 Unverifiable 分类有测试。原开关组合、离线模版、合法旧字段和审计计数仍需各自回归 |
| 67 | 已有 | `test_advanced_reasoning.py` | 步骤错误、缺失或顺序不一致不能靠正确终答案通过 |
| 68 | 部分 | `test_advanced_reasoning.py` | 预算与截断行为有测试，未确认旧 96 Token 配置的真实长轨迹用例 |
| 69–70 | 部分 | `test_advanced_ranks.py`、`test_optimization_candidates.py` | 不均等目标数与空 microbatch 梯度对照。真实 MID 全空窗口的优化器、进度与保存仍需同项断言 |
| 71 | 新增/待环境 | `test_base_four_step_resume.py` | 真实 BASE CUDA 预取步骤用事件计时，若训练窗口内调用整卡同步则失败。运行需要 Linux memfd/eventfd 预取支持 |
| 72 | 新增 | `test_p1_chunked_softcap.py` | CPU/CUDA FP32 三步 AdamW 更新和矩对照。减精度路径已有梯度测试，参数更新仍需专测 |
| 73 | 部分 | `test_inference_qkv.py`、`test_muon_gdn.py` | 推理打包和训练组状态不同路径各有验证。未覆盖全部训练融合权重布局迁移及 AdamW 多步增量 |
| 74–76 | 已有 | `test_round2_resume.py`、`test_base_four_step_resume.py`、`test_lccc_isolation.py` | CUDA FP16 精确续训、RNG 轨迹及 Test 样本不能当去重代表 |
| 77 | 加强 | `test_optimizer_gradient_policy.py` | 单 Rank 缺梯度在复制 AdamW、分片 AdamW 和 Muon 三条路均断言先共同拒绝 |
| 78–79 | 已有 | `test_matrix_optimizer.py`、`test_optimizer_numeric_audit.py` | 分组衰减与独立 FP64 奇异值多项式对照 |
| 80 | 新增/待硬件 | `test_optimizer_gradient_policy.py` | 真实 NCCL 两卡复制与分片更新、每 Rank 状态保存重载及继续更新，用例与 Gloo 共享断言 |
| 81 | 部分加强 | `test_regional_sft.py` | CPU/CUDA SFT 区域加权在极大/极小统一权重下对照 FP64 梯度。其余历史实现仍需逐条极值注入 |
| 82 | 部分加强 | `test_graph_single.py` | CUDA BF16 两 microbatch 且跨重放保留历史损失。真实 BASE reduce-overhead 编译模式仍需整条入口验证 |
| 83 | 加强 | `test_checkpoint_manager.py` | 按当前格式契约拒绝旧版本，覆盖模型、优化器、选择、续训和导出读取，验证元数据及载荷字节不变 |
| 画像 B01–B02 | 未定位入口 | — | 当前数据审计未找到匹配的源画像 manifest 最末次指纹与 complete 声明验证入口 |
| 画像 B03–B04 | 新增/部分 | `test_audit.py` | 覆盖尾逗号错误计数、无虚假记录和非法角色后继续处理。原画像 complete/partial 状态机未定位 |
| 画像 B05–B06 | 未定位入口 | — | 当前 data_auditor 未定位同一画像系统的清洗模拟双路径 |
| 画像 B08 | 部分加强 | `test_distributed_plan_recovery.py` | 已覆盖相同 Linux 发布竞态的 DCP 路线。未定位原画像发布代码 |
| 画像 R03 | 未定位入口 | — | 未定位画像系统的 SQLite 游标或索引恢复流程 |
| 补充 1 | 部分 | `test_optimization_audit_regressions.py`、`test_round2_numeric.py` | 已有 BF16 来源表的小更新和优化器重启；真实 BASE 极小 Token 权重零更新尚未注入 |
| 补充 2 | 新增 | `test_distributed_plan_recovery.py` | 真实单 Rank Gloo DCP 传输后提交前中断，保留 staging，重试相同路径并逐字节恢复 |
| 补充 3 | 新增 | `test_capability_evaluation.py` | 让实际模型应答器裁掉 EOS 后进入 RL 评测汇总，对照有 EOS 与预算耗尽的终止率和截断率 |
| 补充 4 | 新增 | `test_tokenizer.py` | Tokenizer 替换前中断后旧版本仍可加载，重试后当前版本可读 |
| 补充 5 | 已有 | `test_optimizer_gradient_policy.py`、`test_checkpoint_faults.py` | 单 Rank 恢复失败同步传播 |
| 补充 6 | 部分 | `test_optimizer_numeric_audit.py` | AdamW 平方溢出时原子拒绝。尚无保证权重乘法后可表示的极值被成功更新的测试 |
| 补充 7–8 | 部分 | `test_optimizer_numeric_audit.py`、`test_distributed_plan.py` | 有 Muon 动量极值、FP64 参考与 FP32 梯度平均数学对照。未确认实际内核相反符号大动量和真实集合归约极值 |
| 补充 9 | 未定位入口 | — | 未找到原生 WordTokenizer 或 NANOCHAT_TOKENIZER_TYPE 路径 |
| Embedding 梯度 | 已有 | `test_embedding_update_trajectory.py`、`test_compiled_embedding_replay.py` | 重复 Token、编译梯度和重启后参数比较 |
| FlashAttention 反向 | 部分加强 | `test_autoregressive_numerics.py` | FA2 BF16 GQA 与 SDPA 在 18 组种子和长度下的梯度对照，另比对第 1 步参数增量及 Adam 双矩。未证明所有形状和硬件都逐位确定。 |

## 2026-12-26 补充回归

本轮只补测试和索引。常规清单从 324 项增加到 358 项。数量按 pytest 参数展开，多个场景可以覆盖同一缺陷。

| 复现场景 | 新增项数 | 入口与断言 |
| --- | ---: | --- |
| SFT 缓冲区内容偏差 | 3 | [test_sft_trajectory.py](test_sft_trajectory.py) 保持监督数量和数据指纹不变，分别移动监督掩码、替换区域、互换记录顺序。自动续训回退，指定损坏步不产生下一次更新。 |
| 非主 Rank 缺少 AdamW 二阶矩 | 2 | [test_stage_preflight_sampling.py](test_stage_preflight_sampling.py) 通过真实双进程 Gloo 运行 CPT，分别检查 AdamW 与 CPU AdamW 的发布、模型读取、续训选择和强制恢复。 |
| 生成途中重载 Transformer 子树 | 4 | [test_cache_owner.py](test_cache_owner.py) 在 CPU、CUDA 上覆盖加载成功与部分复制后报错。旧生成器拒绝续用，重新预填可用。 |
| 实验结果复用与设备探测 | 2 | [test_training_launchers.py](test_training_launchers.py) 实际串联 Bash 和 Python CLI。完整记录可以复用，残缺记录阻止跳过并保留原 CSV。隐藏 CUDA 时默认一个进程。 |
| 编译 SFT 求和损失、显存、冻结权重和参数更新 | 6 | [test_autoregressive_numerics.py](test_autoregressive_numerics.py) 验证 5,760 个位置中 1,113 个有效目标的整图编译，比较仅权重梯度与同时计算输入梯度的峰值分配，覆盖两种冻结执行路径，以及稀疏与 FA2 首步参数增量和 Adam 双矩。 |
| BF16 GQA 在序列边界的反向差异 | 16 | [test_autoregressive_numerics.py](test_autoregressive_numerics.py) 保留原来的 17、65 两例，扩至 3 个随机种子 × 6 种长度，梯度相对 L2 仍须小于 0.001。 |
| 清单选择器失效 | 1 | [test_branch_validation.py](test_branch_validation.py) 调用 pytest 的实际收集器，拒绝失效、空或重复的测试选择。 |

在 WSL 的项目环境中从仓库根目录运行。第二条命令可独立检查清单，适用于第一条命令在收集阶段就失败的情况。

```bash
python -m pytest -q --runxfail @tests/audit_regressions.txt
python -m pytest -q tests/test_branch_validation.py::test_audit_regression_nodes_collect
```

### 编译后解冻权重的独立复现

[reproduce_compiled_unfreeze.py](reproduce_compiled_unfreeze.py) 使用原生 PyTorch Linear 和项目的 BF16 输出层做对照。该文件按仓库的 `reproduce_*.py` 惯例显式运行，不计入 358 项常规回归。

```bash
python -m pytest -q --runxfail tests/reproduce_compiled_unfreeze.py
```

WSL、PyTorch 2.9.1+cu128、RTX 4060 Ti 上，普通执行与重置编译缓存后重新编译共 4 项通过。冻结权重完成首次编译，再原地解冻并复用同一个编译对象的 2 项均失败。输入梯度存在，权重梯度仍为空。用例保留失败断言，退出码为非零。尚未确认项目的正式训练入口会在两次执行之间这样切换权重状态。不能用常规清单通过推断这条路径已修复。

## 早期执行记录

在 WSL 的项目虚拟环境中，用 Python 3.10、PyTorch 2.9.1+cu128 和单张 RTX 4060 Ti 复验本轮新增及强化的定向用例。去掉中途重跑，62 项通过，2 项按环境条件跳过，1 项预期失败。

- CPU 和 CUDA 实测包括加权梯度、分块损失的 AdamW 参数和矩、BF16 双微批 CUDA Graph 输出、低精度常驻推理权重复制。
- 真实 BASE 子进程验证有限 Loss 累加与全空窗口。实际 Gloo 验证分 Rank 状态保存恢复、DCP 归档重试以及原子发布。
- 多卡 NCCL 需要两张可见 CUDA GPU。真实 BASE 预取入口需要当前 Python 提供 Linux memfd 和 eventfd API。这两个用例在本环境跳过。
- 规模训练 Launcher 的单卡默认进程数用例是严格预期失败。生产实现未在本次测试改动中修改。
- 未运行全仓测试或固定训练基准的性能 A/B，未将表中部分覆盖和未定位入口计为完整覆盖。

