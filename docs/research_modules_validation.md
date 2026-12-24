# 模块化研究框架的 A800 验证记录

后续补测见 [A800 外部内核、开发集与蒸馏复验](flash_validation.md)。以下保留首轮测试记录。

**整体状态为 BLOCKED。** 定向测试有一项依赖不可用的 Linux 隔离环境。单卡合成实验和对应的恢复核验已完成。未执行正式语料训练、模型发布或生产配置晋级。

## 1. 修改摘要与基线

基线为本地 main 的 `b694536219f6bd20b65bc541037a6080f365a6e1`，保留工作区已存在的修改，包括[上轮门控与实体绑定实验](gate_binding_validation.md)。基线对照使用早期云端源码快照，按 LF 归一后核对 GPT 文件与该提交的 Git 对象一致。验收前重点检查模块互相污染、模型与检查点不一致、优化器状态误用、上下文越界和推理状态串行复用。原计划由配置解析、独立数值参照、实际更新、重载和 A/B 逐级验证。

| 改动位置 | 目的和关键调用 |
| --- | --- |
| `runs/research_modules.json`、`scripts/{launch_text,scaling_law,research_modules}.py` | 共享启动器进入 plan、components、describe、execute_grid 和 module_results，先检查配置，再绑定实际检查点和比较数据 |
| `nanochat/attention/__init__.py`、`ffn.py`、`gpt.py`、`training_routes/grouped_linear.py` | attention_class 增加纯 GDN。稠密与分组 FFN 复用静态激活注册表，新增 GEGLU |
| `model_config.py`、`attention_common.py`、`context_policy.py`、`training_routes/{architecture,rotary,context_extension,stage_options}.py`、`eval/context_validation.py` | 位置配置、频率缩放、缓存增长与评测容量分开，扩窗后更新现有层。固定训练形状在编译前分配 |
| `gpt.py`、`optim.py`、`runtime_consistency.py`、`training_routes/{decay,mtp}.py`、`scripts/{training_cli,base_train,chat_sft}.py` | setup_optimizer 选择矩阵 Muon 或 AdamW，训练调度、状态检查、SFT 继承和 MTP 清理使用矩阵组身份 |
| `nanochat/reasoning/scaling.py`、`scripts/reasoning_search.py` | Policy、search 和评分头加载分别管理生成、重排、提示词隔离和停止条件 |
| `nanochat/{continuous_batch,model_stats,flash_attention}.py`、`scripts/chat_serve.py`、`eval/infer_bench.py` | tick 逐块预填充，服务线程处理无输出的中间块。按真实 KV 层计费。稳定 CPU BF16 SDPA |
| `scripts/probe_native_context.py`、下列 tests 文件 | 原生长度实测，覆盖配置拒绝、数值、恢复、推理和入口回归 |

## 2. 影响范围

主链为训练入口 → 参数解析 → 模型构造 → BASE 更新和保存 → 恢复或阶段继承 → 推理与评测。检查点新增可选 position 配置和矩阵优化器信息，旧记录仍按旧规则解析。文本迭代与验证器在生成层工作。注意力、专家、激活、残差和位置策略分别选择，支持范围详见[使用指南](research_modules.md)。保留旧门控配方及各显卡的正式训练入口。

## 3. 历史风险核验

| 风险 | 结果与边界 |
| --- | --- |
| CUDA 异步与生命周期 | 单卡前后向、图相关测试、CPU 和 CUDA 分块请求通过。未做多流压力或显存长期泄漏测试 |
| 浮点 | CPU BF16 打包一致性、优化器数值与长序列梯度检查通过。FP8 跳过 |
| 有效监督 | 17 组每组 630 个监督 token，12K 两组各 24545 个。优化器及阶段训练回归通过。未对全部阶段注入全零监督故障 |
| 采样和边界 | 候选、验证预算、提前停止、位置容量和越界检查通过。沙箱项目任务受阻 |
| KV 与推理 | 分块、独立生成、取消、HTTP、复合缓存、实际层数计费通过。外置 FA 内核部分跳过 |
| 检查点 | 校验配置摘要、阶段继承、中断续训、网格重验和调度漂移。未验证跨集群恢复 |
| 数据及分词器 | 云端合成分片、词表绑定、受监督计数、训练与验证数据指纹。正式语料与保留评测集未使用 |
| 分布式和优化器 | 矩阵分组、AdamW 对照和 Muon 回归通过。多卡、专家并行与跨节点通信未实测 |
| 性能与质量 | A800 短基准见第 7 节。未完成正式训练的质量、稳定性或吞吐评测 |

## 4. 新发现问题

| 编号 | 级别 | 根因及处理 | 证据 |
| --- | --- | --- | --- |
| R1 | P1 | 计划器丢弃显式 false，可能改变文档隔离。按 argparse 开关生成反向参数并核验训练策略 | research_modules 测试和 12K 运行 |
| R2 | P1 | 模型宽度或专家数改变实际衰减。核对有效衰减、预热、退火和最终学习率比例，漂移即拒绝合并 | research_modules 和恢复测试 |
| R3 | P2 | 配置摘要不同仍可能得到相同窗口或缩放。用生效窗口及缩放判重 | 无效窗口与单位缩放用例 |
| R4 | P2 | 纯递归层不保存逐 token KV，原统计高估并发成本。按真实层求和，零 KV 时不报告容量估算 | recurrent_kv_stats 和 infer_bench |
| R5 | P2 | CPU BF16 SDPA 在打包和独立文档间舍入不同。保持缓存类型，在 CPU 上以 FP32 计算并一次舍入 | 旧快照复现，原容差和新增梯度参照均通过 |
| R6 | P1 | 项目任务依赖 /usr/bin/bwrap。实例缺少该工具，创建用户命名空间也被拒绝。保留拒绝执行行为 | test_domain_curriculum.py::test_project 失败 |

## 5. 实际运行

按用户指定，全部项目代码在云端 Linux 运行。Ubuntu 22.04.3，Python 3.11.10，PyTorch 2.9.1+cu128，CUDA 构建版本 12.8，驱动 535.104.05，单张 NVIDIA A800 80GB PCIe。CPU 测试也在该实例执行，未做 WSL 本机验证。

最终九组按下面的顺序分别通过 135、45、100、71、188、51、82、55、1 项。合计 **728 通过，1 失败，43 跳过**，一条 TF32 性能提示。重复调试及旧快照结果未计入。跳过涉及外置 flash_attn、FA3 加载及精度限制、fla 和硬件不支持的 FP8。PyTorch 自带的 fa2-torch 路径已实测。

```bash
export OMP_NUM_THREADS=1
python -m pytest -q -rsf tests/test_ffn_registry.py tests/test_model_config.py tests/test_model_optimization_config.py tests/test_text_profiles.py tests/test_moe_grouped.py tests/test_gate_ablation.py tests/test_vendor_attention.py tests/test_full_sequence.py tests/test_context_curriculum.py tests/test_context_policy.py
python -m pytest -q -rsf tests/test_reasoning_search.py tests/test_reasoning_loop.py tests/test_domain_curriculum.py tests/test_online_reward.py
python -m pytest -q -rsf tests/test_optim.py tests/test_optimizer_gradient_policy.py tests/test_optimizer_numeric_audit.py tests/test_embedding_precision_optimizer.py tests/test_runtime_consistency.py tests/test_text_runtime_guards.py tests/test_base_four_step_resume.py tests/test_chat_sft_core.py
python -m pytest -q -rsf tests/test_matrix_optimizer.py tests/test_rotary_modules.py tests/test_lr_policy.py tests/test_optimization_audit_regressions.py tests/test_a25_production_freeze.py tests/test_text_integrity.py
python -m pytest -q -rsf tests/test_continuous_batch.py tests/test_engine.py tests/test_kv_cache_gpt.py tests/test_launch_text.py::test_ablation_launcher_binds_gpu_before_execution tests/test_training_cycle.py tests/test_text_lifecycle.py
python -m pytest -q -rsf tests/test_recurrent_kv_stats.py tests/test_infer_bench.py tests/test_precision_policy.py tests/test_optimization_experiments.py tests/test_attention_upgrades.py::test_latent_cache tests/test_launch_text.py::test_shell_ablation_does_not_start_default_training
python -m pytest -q -rsf tests/test_research_modules.py tests/test_training_extensions.py::test_experiments tests/test_upgrade_paths.py::test_nine_plans tests/test_upgrade_paths.py::test_moe_recipe tests/test_attention_fallback.py tests/test_attention_dropout.py
python -m pytest -q -rsf tests/test_probe_native_context.py tests/test_checkpoint_manager.py tests/test_stage_graph.py
NANOCHAT_TEST_TEXT_CHAIN=1 CUDA_VISIBLE_DEVICES='' python -m pytest -q -rsf tests/test_text_curriculum_smoke.py
```

17 个受 Git 管理的 Shell 文件逐一通过 `bash -n` 和 LF 检查。云端旧副本中的 CRLF 已同步为工作区当前的 LF。A800、A100、3090、4060_full、4060 都以 `--only ffn --estimate` 生成 12 个计划。只有 A800 进行了真实 GPU 训练。下列缩短版配方和原始结果保存在报告包中。

```bash
bash runs/A800.sh ablation runs/research_modules.json --output preview-modules --estimate
export TORCHDYNAMO_DISABLE=1
bash runs/A800.sh ablation smoke-modules.json --output modules-grid --execute
bash runs/A800.sh ablation smoke-modules.json --output modules-grid --resume-grid
bash runs/A800.sh ablation context12.json --only position --output ctx12 --execute
bash runs/A800.sh ablation context12.json --only position --output ctx12 --resume-grid
python -m scripts.probe_native_context --lengths 12288 131072 1048576 --output context-report.jsonl
```

## 6. 数值、恢复与推理

- 默认计划仅预览 51 个任务。缩短版 seed 42、词表 512、4 层、宽 256、长度 128、每步 256 token、共 3 步。17 个配置全部完成并通过重验，验证 BPB 介于 1.884396 和 1.884475。两组 12K BASE 在合成连续流上各运行 2 步并重验，BPB 按五位小数均为 1.73773。这些结果用于验证执行一致性。
- CPU 端四步 AdamW 连续训练与中断恢复对照通过，SFT 能继承已保存的 AdamW 状态和矩阵学习率。合成分词器 → BASE 中断及恢复 → CPT → SFT → 蒸馏 → RLVR → DPO → 固定评测通过。确定性 GPU 基准 8 次从相同 RNG 种子出发，首尾损失一致。未验证跨设备 RNG 逐位相同。
- 旧快照的 KDA 加门控 MLA 在 CPU BF16 下有 14/1536 个 logits 超出原容差，最大绝对差 0.000030517578125。诊断显示尾部 Q、K、V 的最大差均为 0，注意力输出最大差为 0.00390625。修正后原测试通过。
- 复用合成实体绑定 SFT 检查点第 1200 步。用独立的 16 对训练、4 对验证样本拟合 pair 头两个 epoch，验证准确率仅 0.5。固定 seed 42，3 个候选、2 次文本改写、草稿来源 latest，关闭算术验证和提前停止。两次候选同为 4321、4321、4321、6789、6789。末条策略选 6789，验证器选中正确的 4321。各消耗 25 个生成 token，验证器另用 88 个输入 token。单例不支持质量提升结论。

下表来自单层、单头、宽度 64、词表 128 的原生全因果 BF16 单序列实验。每行均重新初始化，全部位置有监督。记录裁剪前的全局梯度范数和 LM 输出矩阵更新的 L2 范数。峰值是 PyTorch 分配的字节数，不包含运行时保留池或其他进程。

| token 数 | Loss | 梯度范数 | 参数更新 | 峰值字节 |
| ---: | ---: | ---: | ---: | ---: |
| 12,288 | 4.852127 | 0.072189 | 1.254138 | 68,048,896 |
| 131,072 | 4.852049 | 0.022232 | 1.254136 | 644,405,248 |
| 1,048,576 | 4.852060 | 0.007809 | 1.254130 | 5,027,845,632 |

## 7. 性能对照

单卡、关闭编译、确定性算法、固定随机数据、4 层 GQA、宽 256、FFN 1152、批次 4 × 512、BF16、SDPA、矩阵 Muon。两版各 4 个独立进程，按 ABBA、BAAB 交错运行。每次预热 12 步，随后测 5 个 20 步窗口并同步 CUDA。吞吐量按 20 个窗口用时的中位数换算，时间为每版 400 步总和。每次预热末和测量末损失分别为 4.383242 和 0.876525。

| 指标 | 基线 | 修改后 | 变化 |
| --- | ---: | ---: | ---: |
| 有效 token/s | 62,978 | 62,550 | −0.68% |
| 峰值分配字节 | 203,500,544 | 203,500,544 | 0% |
| 测量时间（秒） | 13.056 | 13.211 | +1.19% |

短基准没有显示加速。初次较短的确定性试跑曾测到吞吐下降 5.06%，优化 CUDA 分支并增加交错重复后得到上表。CPU BF16 转换的性能代价、编译模式、多卡、正式长序列吞吐及完整生命周期峰值仍未验证。

## 8. 最终结论

**BLOCKED**。R6 需要有可用 Bubblewrap 和用户命名空间的隔离环境。没有绕过沙箱，也没有用正式权重或私人语料补齐测试。实验可复查，尚无依据修改正式模型方案。单序列 1M 更新只验证小模型的计算可行性，正式规模、长文质量和多种子收益均待验。

本次生成的报告包位于 `outputs/research-modules-a800.tar.gz`，SHA-256 为 `9ad3db8afef98285719a6e7f9b4fe482946eb2f7b42f3444b6b0b9e018aaf12a`。包内含 20 个结果或配置文件，不含模型权重与训练语料。
