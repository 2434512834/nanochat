# 前沿训练与评测技术复核

**PARTIAL**。2026-12-25 在项目基线 `ce3656fa8eedbbd4c56006c91279eadbd35d64ea` 上复核指定的 20 个上游项目。另核对模型发布方的系统卡、论文、模型卡和实现。原始源码用于确认入口及算法，研究结果用于确定值得验证的假设。没有运行外部训练栈、下载模型权重、调用付费服务或执行分布式验收。

**本轮取舍。** 优先核对有效监督分母、优化器更新边界、断点一致性和评测证据。DSA 长上下文先在现有稀疏算子中测索引、访存与重算。新框架会同时改变参数布局、通信和恢复语义，当前缺乏整体迁移依据。对照均应先锁定输入、初始化、精度、数据顺序、监督 token、停止条件及硬件。没有本仓独立重放或能力结果的项目不作为晋级依据。

上游代码链接指向本轮读取的默认分支及函数附近行号。分支会移动，复跑时须先固定提交、子模块和依赖。论文与默认分支可以跨版本，表内数字均属于所引作者及其原实验。没有可信单项消融时明确缺失。成本按本仓新增约束估计，低表示只读审计或测试，中表示局部适配和重新校验，高表示改变分片、模型结构、执行器或需要集群。仅在本项目确实存在同类入口时列出入口，名称相似不代表等价。

## 一、分布式与训练生命周期

| 上游源码定位 | 核心计算和公开证据 | 本仓状态、引入条件与验收 |
|---|---|---|
| 1. [TorchTitan](https://github.com/pytorch/torchtitan/blob/main/torchtitan/train.py#L21) | [Trainer.train_step](https://github.com/pytorch/torchtitan/blob/main/torchtitan/trainer.py#L313) 在累积窗口统计损失与路由计数，构造全局分母。按各目标的损失和除以相应有效 token 总数。[训练论文](https://arxiv.org/abs/2410.06511) 覆盖 Llama 3.1 8B 至 405B，未单独量化该计数分支。 | `scripts/base_train.py` 已有全局监督计数。低成本先核查多目标错用分母，比较不等有效长度、零监督局部批和全批 FP64 参考。分布式结果 **NOT VERIFIED**。 |
| 2. [Megatron-LM](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/pipeline_parallel/schedules.py#L966) | `get_schedule_table → forward_backward_pipelining_with_interleaving` 将物理阶段切成多个虚拟模型块，交错前反向减少空闲。[论文](https://arxiv.org/abs/2104.04473) 报告特定并行布局中吞吐改善超过 10%。 | `nanochat/distributed/topology.py` 的拓扑声明不能代替跨级激活传递。成本高。仅在多卡流水线有明确空闲后比较同层切分、非交错和交错，核对微批顺序、末批气泡、激活峰值及整步梯度。 |
| 3. [DeepSpeed](https://github.com/microsoft/DeepSpeed/blob/master/deepspeed/runtime/zero/stage3.py#L143) | `DeepSpeedZeroOptimizer_Stage3` 管理参数、梯度及优化器分片。理想的均分持久状态近似总量除以数据并行度，还要计逐层收集与通信缓冲。[ZeRO 论文](https://arxiv.org/abs/1910.02054) 给出 400 GPU、超过 100B 参数实验，不能视为当前 Stage 3 单项复现。 | `nanochat/optim.py` 的 Muon 需要完整矩阵做近似极分解。不能在任意行片上独立正交化。`distributed/fsdp.py` 等新路径仅开发。成本高。整矩阵边界或先还原完整矩阵，逐项比对动量、归一化、裁剪和重启。 |
| 4. [OLMo-core](https://github.com/allenai/OLMo-core/blob/main/src/olmo_core/train/trainer.py#L634) | `Trainer.fit` 调度训练模块、加载器和检查点，`TrainerStateDict` 记录训练进度。[Olmo 3 7B Think](https://huggingface.co/allenai/Olmo-3-7B-Think) 披露预训练及 SFT 使用本栈，后训练指标不能归功于单个恢复组件。 | `nanochat/checkpoint_manager.py` 与 `scripts/stage_pipeline.py` 已分离已提交状态和候选。中成本补断电注错，验证模型、优化器、随机流、packer、样本曝光及有效 token 一致，丢片须拒绝，旧版本保持可读。 |
| 5. [Open-Instruct](https://github.com/allenai/open-instruct/blob/main/open_instruct/dpo_tune_cache.py#L527) | `dpo_tune_cache → dpo_utils.compute_loss → accelerator.backward` 按目标使用参考分数缓存。DPO 优化选择与拒绝回复相对参考模型的对数概率差。[Olmo 3 分阶段表](https://huggingface.co/allenai/Olmo-3-7B-Think) 的 AIME 2024 从 SFT 69.6 至 DPO 74.6，MATH 从 94.4 至 92.4。 | `scripts/chat_dpo.py → training_routes/preference.py` 已有目标函数。若参考前向占比高，再试缓存。中成本，缓存键必须包含模型、分词器、提示模板、掩码和长度。对齐参考分数、逐参数梯度及跨域退化。 |
| 6. [verl](https://github.com/verl-project/verl/blob/main/verl/trainer/main_ppo.py#L147) | `main_ppo.run_ppo → TaskRunnerV1.run → trainer.init / fit` 分离数据流与训练角色。[HybridFlow](https://arxiv.org/abs/2409.19256) 将训练与生成的参数布局转换纳入调度，在论文各自基线下报告 1.53 至 20.57 倍吞吐。 | `nanochat/rollout`、`training_routes/policy.py` 有采样和策略滞后控制，未证明跨集群角色并行。成本高。先固定同批轨迹和旧策略概率，对比同步与异步，测队列等待、版本差、偏差与失败恢复。 |
| 7. [TRL](https://github.com/huggingface/trl/blob/main/trl/trainer/grpo_trainer.py#L2508) | `GRPOTrainer._generate_and_score_completions` 以同题候选奖励相对均值为优势，可选组内、全批或不除标准差。[官方说明](https://huggingface.co/docs/trl/grpo_trainer) 讨论难题权重偏差，没有跨数据集统一增益。 | `training_routes/advantages.py` 已有 GRPO、RLOO 等。低成本以固定奖励向量、并列和全同组验证。无差异不更新，同有效动作预算对比裁剪率、KL、活跃组和真实题目正确率。 |
| 8. [Transformers](https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py#L188) | `LlamaAttention.forward → repeat_kv / eager_attention_forward` 让多个查询头共享键值头。缓存元素数正比于 KV 头数。[Llama 3.1 卡](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) 给出 GQA 模型成绩，无单一注意力因果结论。 | `nanochat/gpt.py` 已按 n_kv_head 配置。优先低成本验证权重映射、旋转位置、掩码、完整预填充与逐 token 缓存一致性。结构转换需重训或单独校验，不默认改头数。 |
| 9. [Accelerate](https://github.com/huggingface/accelerate/blob/main/src/accelerate/accelerator.py#L1128) | `Accelerator.accumulate → _do_sync` 在累积边界控制同步。[可变长度示例](https://huggingface.co/docs/accelerate/usage_guides/gradient_accumulation) 强调按真正参与损失的目标计数。示例仅说明更新口径。 | 本仓标签可能已右移，不能再次截掉首项。已有 `scripts/stage_train.py` 和 BASE 路径。低成本检查等 token 不等长度、最后残批、重试及归约次数，禁止在优化器已有归约时再平均。 |
| 10. [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF/blob/main/openrlhf/trainer/ppo_trainer.py#L406) | `PPOTrainer.fit` 组织采样、训练与检查点，策略更新比较新旧动作概率并约束偏移。[论文](https://arxiv.org/abs/2405.11143) 在其模型与对照下报告 1.22 至 1.68 倍训练效率。 | `scripts/rlvr_train.py` 的组优势和裁剪不等于完整价值网络 PPO。成本高。先证明奖励排序可泛化，再评估引入 critic。固定轨迹逐 token 校验旧策略、回报、掩码与 KL，比较有效样本每 GPU 小时。 |

## 二、推理内核与可复现评测

| 上游源码定位 | 核心计算和公开证据 | 本仓状态、引入条件与验收 |
|---|---|---|
| 11. [vLLM](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/kv_cache_manager.py#L535) | `KVCacheManager.allocate_slots` 将请求的逻辑 token 位置映射到物理块，减少尾部浪费。[PagedAttention](https://arxiv.org/abs/2309.06180) 在同延迟的特定服务负载下报告吞吐 2 至 4 倍。 | `nanochat/engine.py::KVCache` 有增量推理，未验证同级分页调度。高成本，仅用于并发服务。比对高低并发、尾块、取消与块复用，验逐 token 输出、峰值、首 token 和尾延迟。 |
| 12. [SGLang](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/radix_cache.py#L429) | `RadixCache.match_prefix / insert` 以基数树共享公共前缀，复用已计算状态。[论文](https://arxiv.org/abs/2312.07104) 报告整个系统在部分任务最高 6.4 倍吞吐，多项机制共同贡献。 | `engine._PrefixCache` 已有模型版本及域隔离约束，树形替换成本中到高。只有高复用请求值得测，比较冷启动、冷热混合、逐出、模型热切换和不同用户前缀。泄漏或跨模型命中直接拒绝。 |
| 13. [FlashAttention](https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/flash_attn_interface.py#L1338) | `flash_attn_varlen_func` 通过累计长度划分序列，分块在线维护 softmax 最大值与归一化和，避免完整注意力矩阵落显存。[FA2 论文](https://arxiv.org/abs/2307.08691) 报告 A100 上相对前版约两倍算子加速。 | `nanochat/attention/fa2_train.py::packed_fa2` 和 `flash_attention.py` 已有路径。中成本按 BASE、文档隔离与推理逐项记录真实内核。A800 社区 FA3、SDPA、DSA 和 QSA 必须区分，验证文档不串读、全部梯度及整步吞吐。 |
| 14. [flash-linear-attention](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_delta_rule/chunk.py#L190) | `chunk_gated_delta_rule` 在分块内求解依赖，跨块传递状态。衰减旧状态，按值和当前预测的差更新键值记忆。[Gated DeltaNet 论文](https://arxiv.org/abs/2412.06464) 报告语言建模和检索实验，未验证本仓封装。 | `nanochat/attention/gdn.py → fla_train.fla_delta` 已有可选接口。中成本先核查布局、门控参数化、卷积 taps 和状态清零。独立 FP32 参考逐输入 VJP，覆盖 7/8、127/128/129、文档边界、极值及错移注入。原容差失败不得以吞吐抵消。 |
| 15. [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/evaluator.py#L403) | `evaluate` 按任务生成请求、收集模型响应、逐题处理并聚合。[方法复盘](https://arxiv.org/abs/2405.14782) 指出可复现评测的多种协议差异，不能给出普适得分增量。 | `eval/strict_run.py → strict_evidence.collect` 新增可选原始回执。低成本校验同一提示、答案抽取、重复 ID、缺题、来源及聚合。原始数据和检查点绑定不能证明外部执行器诚实。 |
| 16. [RULER](https://github.com/NVIDIA/RULER/blob/main/scripts/eval/evaluate.py#L83) | `run_evaluation_per_task` 读取预测和参考，按任务选择指标。[原论文](https://arxiv.org/abs/2404.06654) 比较 17 模型、13 任务，简单单针高分仍可能伴随长上下文显著退化。 | `eval/strict_run.dataset` 的 ruler 仅为单个参考答案精确检索。中成本分长度、针数、位置、跨跳和聚合评测，固定输入生成器和 tokenizer，拒绝静默截断，不把容量探测当有效上下文。 |
| 17. [LongBench](https://github.com/THUDM/LongBench/blob/main/LongBench/eval.py#L61) | `scorer / scorer_e → dataset2metric` 逐题匹配子任务指标，多个答案取较佳参考。[论文](https://arxiv.org/abs/2308.14508) 在 8 个模型上观察到长序列微调和位置扩展有帮助。 | `eval/strict_evidence.py::_longbench` 只支持三类数字计数与段落检索。低成本与[指标源码](https://github.com/THUDM/LongBench/blob/main/LongBench/metrics.py#L43) 逐题比，缺失引用或未知任务拒绝。真实 QA、摘要和代码需独立执行器。 |
| 18. [SWE-bench](https://github.com/SWE-bench/SWE-bench/blob/main/swebench/harness/grading.py#L298) | `get_eval_report → get_resolution_status` 核对原错转对和原对保持，关注补丁引发的回归。[初版论文](https://arxiv.org/abs/2310.06770) 最佳 1.96%，题集与今天的 Verified 不同。 | `nanochat/agent/repository.py` 有受限仓库任务，严格评测目前消费 resolved 回执。成本高，要求已审核镜像和快照。原版、正确补丁、破坏旧测试和超时都需独立判定，禁止宿主执行。 |
| 19. [OSWorld](https://github.com/xlang-ai/OSWorld/blob/main/desktop_env/desktop_env.py#L621) | `DesktopEnv.evaluate` 从任务配置取终态、参考及判分器，支持任务结束后检查。[论文](https://arxiv.org/abs/2404.07972) 报告初代最佳模型 12.24%，不能代表当前模型水平。 | `scripts/vision_chat.py` 和虚拟工具并未形成真实桌面闭环。成本高。限授权离线可重置环境，检查视觉定位、动作、终态和越权副作用，失败须复位。真实执行 **BLOCKED**。 |
| 20. [τ²-bench](https://github.com/sierra-research/tau2-bench/blob/main/src/tau2/orchestrator/orchestrator.py#L252) | `BaseOrchestrator.run → _execute_tool_calls` 编排代理、用户和共享环境。[双控制研究](https://arxiv.org/abs/2506.07982) 观察到从无用户到双控制后的表现下降。 | `nanochat/agent/session.py` 已有交互状态，未覆盖同一外部世界的独立用户动作。中高成本先用离线受控用户模拟，比较单方和双方操作、并发冲突、权限、终态和重复成功率。 |

## 三、公开模型证据与复现边界

以下仅选择有明确版本和上下文的代表结果。不同评测器、预算、工具、温度和保留规则形成不同实验，不能混排成一个能力排行榜。权重维度、推理代码、训练代码和真实运行日志需要分别核实。

| 系列与原始资料 | 可核实的事实或作者报告 | 在本项目中的决策及反例 |
|---|---|---|
| [GPT-6 Astra 系统卡](https://deploymentsafety.openai.com/gpt-6-astra)、[GPT-6.3 Astra 系统卡](https://deploymentsafety.openai.com/gpt-6-3-astra) | 公开层面可确认数据经过隐私处理，推理模型使用强化学习，评估包含工具权限。6.3 卡中 NanoGPT 任务限定单张 H100、两小时开发、达到目标验证质量，报告平均节约基线训练时间 89.43%。这个百分比衡量代理优化指定训练脚本的能力。 | 不能据此推算 GPT-6 自身训练成本、nanochat 的加速比或模型架构。可借鉴同质量比较达标时间，分开算搜索预算、失败成本和最终训练时间。未核到完整训练源码、参数规模与配方。 |
| [Claude 系统卡索引](https://www.anthropic.com/system-cards)、[Opus 4.6 发布评测](https://www.anthropic.com/news/claude-opus-4-6) | 使用可核实的版本化结果。Opus 4.6 在 MRCR v2 的八针、1M 设置下报告 76%。该指标依赖任务构造，不能解释为百万 token 下所有任务的表现。 | 本仓需在实际可运行上下文内做多针、顺序、跨文档、干扰与不可答分层。没有同协议结果，不能给出差距百分点。本轮未核实闭源训练内核和完整数据。 |
| [Olmo 3 7B Think](https://huggingface.co/allenai/Olmo-3-7B-Think) | 上表第 4、5 项分别对应公开训练入口。单看 AIME 2025，SFT、偏好、最终 RLVR 为 57.6、62.7、64.6。其他科目可能下降。 | 优先复用阶段分支与独立门禁。共享父模型，分开 SFT、偏好、可验证奖励，保留每个阶段的父模型、失败样本和跨域退化，以等有效 token 及计算成本比较。 |
| [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)、[技术说明](https://huggingface.co/blog/qwen4)、[模型实现](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4/modeling_qwen4.py#L660) | 文本块以三层 Gated DeltaNet 与一层 QSA 交替，组合专家层。对比 [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) 的第四层为 Gated Attention，后者模型卡 MMLU-Pro 为 85.3。不可把旧分数套给 Qwen4。 | `attention/gdn.py` 与 `attention/qsa.py` 有相近组件。高成本，先分别验递归状态、索引、分段重置、完整梯度和恢复，随后才考虑组合。公开实现不能证明本仓 QSA 内核与其同构。 |
| [DeepSeek-V3.2](https://huggingface.co/deepseek-ai/DeepSeek-V3.2)、[Indexer 实现](https://github.com/deepseek-ai/DeepSeek-V3.2/blob/main/inference/model.py#L401)、[V4 模型说明](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash) | V3.2 的轻量索引器选择候选键。V4 披露 CSA、HCA、Muon 和分域训练后蒸馏。卡内 1M 上下文的单 token 推理 FLOPs 为 V3.2 的 27%、KV 为 10%，明确对应 V4-Pro。 | 本仓 `attention/dsa.py`、`attention/csa2.py` 和 Muon 需分别验证。不能将 Pro 的推理数字用于 Flash 型号或训练。先分离索引成本和 gather、重算，在相同索引下比前反向、梯度、更新和 连续 4 步对 2+2 步。 |
| [Kimi K3 模型卡](https://huggingface.co/moonshotai/Kimi-K3)、[配置](https://huggingface.co/moonshotai/Kimi-K3/blob/main/config.json) | 发布方说明从 SFT 开始量化感知训练，在 max 推理模式报告 GPQA Diamond 93.5。[Kimi K2.5](https://huggingface.co/moonshotai/Kimi-K2.5) 的 SWE-Bench 使用其内部工具和提示框架。 | 硬件格式、量化权重和私有评测器均不能从卡片复现。先验证 BF16 基线，分开记录模型首答、预算增量、外部工具及终态。没有硬件与误差证据前不改生产精度。 |
| [GLM-5](https://huggingface.co/zai-org/GLM-5)、[GLM-5.1](https://huggingface.co/zai-org/GLM-5.1)、[开源索引器](https://github.com/huggingface/transformers/blob/main/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py#L263) | GLM-5 资料披露 DSA 和异步 RL。5.1 卡上 SWE-Bench Pro 报告 58.4，GLM-5 同表 55.1。不能把组合变化归给异步机制。 | 先用独立验证器重放仓库任务，严格区分 Pro 与 Verified。训练端单独控制策略版本差、排队时延和有效动作占比。异步队列在无奖励差异时仍不得产生训练更新。 |
| [Llama 3.1 8B Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) | GQA 自回归模型，经 SFT、RLHF 后训练。五样本 MMLU 宏平均 69.4。相关推理计算见第 8 项。 | 本仓相同宏平均、模板、示例和输出约定尚未核齐。MMLU-Pro 与 MMLU 分开，先以同一候选做 token 级对齐与 K/V 重复参考。 |
| [Mixtral 8×7B 论文](https://arxiv.org/abs/2401.04088)、[稀疏路由参考](https://github.com/huggingface/transformers/blob/main/src/transformers/models/mixtral/modeling_mixtral.py#L95) | 每层 8 个专家中选 2 个加权，约 47B 总参数、13B 活跃。论文报告多个任务与 Llama 2 70B 持平或更好，不能隔离路由收益。 | 对照 `nanochat/latent_moe.py`。先以固定路由比较显式逐专家求和及反向，再记录负载离散、丢 token、路由损失和通信。总参数与每 token 活跃计算各自对齐，专家并行待验。 |
| [SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B)、[训练博客](https://huggingface.co/blog/smollm3)、[注意力实现](https://github.com/huggingface/transformers/blob/main/src/transformers/models/smollm3/modeling_smollm3.py#L152) | 3B 模型公开说明预训练 11T token、BF16。推理模式表中 GPQA Diamond 为 41.7。该结果伴随大数据预算。 | 更适合参照训练阶段记录和同模型双预算评测，不采用其数据量作为 D32 目标。固定中文、英文、数学、代码和拒答开发切片，独立比较计算预算及负迁移。 |

## 四、易混淆的实现细节

* **梯度平均**。设第 r 个进程中第 i 个微批的有效损失和为 `S_ri`，对应监督计数为 `n_ri`。目标为 `ΣS_ri / Σn_ri`。若数据并行规约已除进程数 W，反向前本地损失须按 `W / Σn_ri` 缩放。若底层直接求和则去掉 W。全局分母为零时必须阻止提交。这一口径只适用于按 token 计权目标，不能直接移给成对偏好、等轨迹或多任务加权目标。
* **Muon 与分片**。矩阵正交化迭代用到行或列 Gram 矩阵。把同一矩阵沿行拆开分别求极分解一般不能重建整体结果。参见 [本仓 Muon 实现](../../nanochat/optim.py) 的 `_polar_iterations`。若优先按整矩阵分配，先度量 owner 负载与空闲，再考虑重分片。显存估计必须叠加瞬时聚合和恢复暂存。
* **DSA 的稀疏与索引成本**。[本仓实现](../../nanochat/attention/dsa.py) 的短路径同时约束序列长度 4096 及 `B × T² × index_heads ≤ 64 × 1024²`，还有设备、模式和配置条件。长路径按块选择和收集，训练可重算。只选 K 个位置可以减少最终注意力的键值访问，但逐候选扫描的索引仍可能随 T 平方增长。保留现有保护，先对同一批索引测重复选择、搬运量与反向峰值。若索引跨步复用破坏训练梯度或确定性，应放弃该方案。
* **GDN 与上游差异**。[适配层](../../nanochat/attention/fla_train.py) 先做因果卷积，依据写入次数、门控维度和保存策略分别调 gated delta rule、gated delta product 或 KDA。只验证一个分支不能放行其余分支。仓内封装注明的 fla-core 版本与上游 main 也不能混作同一构建。
* **评测链**。取同一题集和原始响应做离线参考比较，先查缺题、重复和绑定字段，再查逐题判分和聚合。不同数据集或不同生成预算不作同模型配对结论。没有人工授权的真实题库、独立评价器和执行日志时只报告接口覆盖。详见 [19_EVALUATION](19_EVALUATION.md)。

## 五、回到本仓的优先级与证据

1. **P0 正确性**。先验监督分母、溢出不推进、同拓扑严格恢复、训练与封存隔离。参考 [分布式章节](07_DISTRIBUTED_TRAINING.md) 和 [评测章节](19_EVALUATION.md)。新分布式路径按本轮要求仅开发，数学验收、真实多卡更新、多卡重启和规模效率均为 **NOT VERIFIED**。
2. **P0 质量基线**。在授权数据下固定读题、首答、额外预算、工具和复核协议。上游代码和测试仍需本仓独立适配。新增 `--diverse-facts` 与 `--receipts` 仅解决合成诊断和证据追踪的部分缺口。未获得正式质量提升和独立外部认证。
3. **P1 性能候选**。历史 [A800 D32 筛选](../../实验报告/训练性能与显存/d32_a800_benchmark.md) 中，2K 独立文档 DSA 的微批 2 × 64 约 5,238 有效 token/s。该表为预热不足的短筛选，不能当作本轮复测或 FA3 收益。下一组固定候选索引，分别测 4K 临界、8K 和 12K 的索引器、数据收集与反向重算。增量方案必须逐一隔离并保留内存保护，实际内核和有效监督吞吐均需留证。
4. **高成本候选**。跨机流水、分布式重切、全功能 PPO、桌面环境和多模态联合训练只有在前置正确性与真实单卡基线完成后才考虑。回退时禁用实验入口并指回原模型与清单，不覆盖旧数据、旧检查点或历史结论。

没有可比证据证明项目达到 GPT-6 或 Claude 的能力水平。当前能直接核对的是公开技术、代码入口和部分验证边界。通用质量、长程任务、鲁棒性、授权遵循和大规模训练仍需要本项目自己的对照数据。
