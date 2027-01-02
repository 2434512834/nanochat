# 跨阶段性能覆盖矩阵

源码基线为 10de8eedfe97a5f9ed100b3db52f917f2585705e。RL 是 GSM8K 入口。RLVR 含 chat_rl --multi-task 转入的执行器。项目中的行号以该提交为准，未带路径前缀的模块位于 nanochat/，训练入口位于 scripts/。

✅ 有执行证据，合成组件证据只覆盖对应配置。🟡 可用且默认关闭或需选择适用模型。🟠 配置或相似功能未到达所述热路径。🔻 存在降级或拒绝条件。❌ 缺少等效接线。🔵 共用实现或通过 checkpoint 继承。⚪ 不适用。❓ 待 GPU 验证。

F 表示四个后训练入口均有等效实现。P 表示仅部分阶段、子路由或硬件具有等效实现。B 表示四阶段均无等效接线。U/R 分别标记受配置旁路和回退影响的项目，同一行可同时标记。F 表示源码覆盖，不要求各入口默认开启或完成正式长作业验证。R 区分自动替代和显式拒绝，条件及证据见 [回退分析](FALLBACK_ANALYSIS.md)。

| 优化项目 | BASE | SFT | RL | RLVR | DPO | 实现位置及函数 | 默认配置 | 实际热路径 | 回退条件 | 证据 |
|---|---|---|---|---|---|---|---|---|---|---|
| B01 F BF16 混合计算 | ✅ | 🔵✅ | 🔵✅ | 🟡✅ | 🟡✅ | common.py:127 resolve_precision_policy，attention/dense.py:78 Linear.forward | BASE、SFT 及通用阶段新启动按设备自动解析；SFT 和通用阶段恢复在无显式覆盖时继承保存策略，默认 RL 由保存策略解析 | BF16 激活/GEMM，敏感算子与主要 master 参数 FP32 | 设备或显式精度切换 | BF16 GQA GPU trace；通用阶段默认精度修复后复核 |
| B02 F TF32 策略 | 🔵❓ | 🔵❓ | 🔵❓ | 🟡❓ | 🟡❓ | common.py:128/192 resolve_precision_policy/apply_precision_policy，checkpoint_manager.py:909 build_model | BF16 CUDA 策略通常允许 TF32；通用 CLI 默认 FP32 strict | FP32 GEMM 数学模式 | strict、非 CUDA、SM<80 | 策略已记录，实际 FP32 Tensor Core 指令待验 |
| B03 B 原生 tensorwise FP8 GEMM | 🟡✅ | ❌ | ❌ | ❌ | ❌ | base_train.py:1195 → gpu_profiles/fp8.py:21 enable → fp8.py:202 _Float8Matmul | --fp8 默认关闭 | Linear forward/dX/dW 调 _scaled_mm | BF16、CUDA、形状和硬件门槛，BASE 验证/生成暂禁 | 启动数值 preflight、FP8 kernel、GPU A/B |
| B05 F R SDPA 内核选择 | ✅ | 🔵✅ | 🔵✅ | 🔵✅ | 🔵✅ | flash_attention.py:338/349/365 _training_sdpa/_selected_sdpa/_sdpa_attention | 4060 fresh 默认 SDPA | 连续注意力、带文档 mask、缓存解码有不同下游 | dtype、mask、窗口与 GQA | profiler operator 及 CUDA kernels，F01 |
| B06 F R 外部 FA2 连续训练 | 🟡🔻 | 🟡❓ | 🟡❓ | 🟡❓ | 🟡❓ | flash_attention.py:67/187/637 _load_flash_attention_2/resolve_attention_backend/flash_attn_func | 入口可显式选择，自动通常选 SDPA | 兼容 dense 前向/反向 | 缺扩展、设备、dtype、头维、架构限制 | 本机显式拒绝，F02 |
| B07 P R 外部 FA3 | 🟡❓ | 🔻 | 🟡❓ | 🟡❓ | 🟡❓ | flash_attention.py:85/118/187/637，chat_sft.py:373 main | 需显式请求并通过设备/扩展检查 | 连续 attention | SFT packed、dropout、外部内核和设备 | 本机未运行该扩展，Ada/Hopper 待验 |
| B08 P R FA2 varlen 文档隔离 | 🟡🔻 | 🟡🔻 | ⚪ | ⚪ | ⚪ | gpt.py:1013 forward → attention/fa2_train.py:18/25 packed_offsets/packed_fa2 | BASE/SFT packed 且选择 FA2 | flash_attn_varlen_func；offset 可跨层共享 | 缺扩展、自动用 masked SDPA；显式限制可拒绝 | packed SDPA 有 trace，FA2 缺包 |
| B09 F GQA/MQA 共享 KV 头 | ✅ | 🔵✅ | 🔵✅ | 🔵✅ | 🔵✅ | model_config.py:GPTConfig，attention/dense.py:182 CausalSelfAttention，flash_attention.py:332 _enable_gqa | 架构决定，实测 Q:KV=4:2 | 更少 KV 头存储；兼容内核直接分组 | 非原生分组路由可扩展 K/V | 两层 GQA profiler，F01 |
| B10 F R Sliding Window | 🔵❓ | 🔵❓ | 🔵❓ | 🔵❓ | 🔵❓ | gpt.py:657/1084 _compute_window_sizes/forward，flash_attention.py:365 _sdpa_attention | window_pattern 和窗设置决定 | 每层窗可不同 | mask 物化、GQA 或缓存窗口限制 | 本轮主 A/B 全窗，待验 |
| B11 B R GDN/KDA FLA 全序列接线（分支） | 🟡❓ | 🔻 | 🔻 | 🔻 | 🔻 | base_train.py:1075/1100/1122 → attention/fa2_train.py:15 → attention/gdn.py:68 → attention/fla_train.py | 主线只在 BASE 接线。实验分支六个后训练入口可显式选 FLA，同阶段恢复读取保存策略 | CUDA BF16，无 KV，T≥8；实验分支限单更新、非 grouped-value GDN/KDA | 短序列、KV 或未配置走仓库内递推；显式选 FLA 但缺扩展或设备不满足准入时拒绝启动 | `exp/posttrain-fla` 的 `55ebfc3` 已在 RTX 4060 Ti 验证 CUDA 内核、文档隔离、loss/梯度和 CPT 恢复。合成打包整步中位耗时：GDN 81.47→48.51 ms，KDA 121.22→48.30 ms。覆盖标记仍对应主线 |
| B12 P R DSA 专用全序列/本地 CUDA 路径 | 🟡❓ | 🔵🔻 | 🔵🔻 | 🔵🔻 | 🔵🔻 | attention/dsa.py:80/118/143，attention/indexed_train.py，gpu_profiles/runtime.py:27 configure | 需 DSA，BASE profile 裁决局部路径 | 索引、筛选及可见梯度 | 相异形状、动态 shortlist、层属性未传 | DSA 功能测试，专用核待验 |
| B13 F R QSA compact/Triton/分块索引 | 🟡❓ | 🔵❓ | 🔵❓ | 🔵❓ | 🔵❓ | attention/qsa.py:17/318 forward，qsa_triton.py、qsa_index_triton.py | qsa_* 模型字段 | QSA 层按预算计算 | reference/compact/Triton 及设备约束 | 源码，候选核待验 |
| B14 F MLA 与 latent KV 表示 | 🟡❓ | 🔵❓ | 🔵❓ | 🔵❓ | 🔵❓ | attention/mla.py，gpt.py:851 uses_latent_kv | 依架构 | 共享投影与 KV 表示 | dense/latent 模型路径不同 | 源码，MLA GPU 待验 |
| B15 P R KV cache / prefill / decode | 🔵❓ | 🔵❓ | ✅ | 🔻 | ⚪ | engine.py:377/392/431/525 generate_steps，rollout/__init__.py:170 sample_group | BASE/SFT 示例与默认 RL 用 Engine，本地 RLVR 直生成 | 每 pass 只需一次 prefill，随后读写 KV | RLVR 本地每 token 全前缀；服务模式独立 | 固定预算生成探针，G01 |
| B16 P 生成只投影最后位置 | 🔵❓ | 🔵❓ | ✅ | ✅ | ⚪ | gpt.py:1150/1198 forward/generate，engine.py:420/544 | logits_mode=last | prefill 尾位置与解码 LM head | 离线 DPO 无解码；在线分支另审 | 源码、生成探针 |
| B17 B R 手工 forward/backward CUDA Graph | ✅ | ❌ | ❌ | ❌ | ❌ | gpu_profiles/graph.py:38/66/122 GraphedTrainStep，base_train.py:1456/2535 | profile 与启动参数条件启用 | 静态输入、分母、梯度、文档 offsets | FP8、分布式、Continual、动态 IndexCache、shape/MoE 门槛 | capture、replay 与 trace |
| B18 F R full-model torch.compile | 🟡❓ | 🔵✅ | 🟡✅ | 🟡❓ | 🟡✅ | base_train.py:1295–1346，gpt_compile.py:13/45，stage_graph.py:41/79 | BASE 随 mode，SFT 自动图或 compile，其余 CUDA 单卡尝试图 | AOTAutograd 可编译 backward；外部目标与 step 留在 Python | 变长、sharding、hook、graph break | DPO 两个 shape specialization，原生日志与组件 trace |
| B19 B R 局部 projection 编译 | 🟡❓ | ❌ | ❌ | ❌ | ❌ | gpu_profiles/projection.py:4 install，execution.py:4 configure | 常用 profile off | BASE 局部包装 | 与整体编译组合有门槛 | 源码 |
| B20 B R 局部 RMSNorm 编译 | 🟡❓ | ❌ | ❌ | ❌ | ❌ | gpu_profiles/rmsnorm.py:7/19 install，execution.py:4 configure | 常用 profile off | BASE 局部包装 | 图和执行模式门槛 | 源码 |
| B21 F 公共 RMSNorm | 🔵✅ | 🔵✅ | 🔵✅ | 🔵✅ | 🔵✅ | gpt.py:79 norm，attention/dense.py:107 LearnedRMSNorm | 模型选无参或 learned | trunk / QK norm | eager/编译使用不同融合 | GPU 公共算子 |
| B22 P U R Triton softcap CE | ✅ | 🔵✅ | 🔵✅ | 🟠 | 🟠 | gpt.py:262/1185 _training_loss，training_routes/softcap_ce.py，stage_objectives.py:7 | native+Triton 构造默认；BASE 再裁决 | BASE/SFT/RL 的 GPT dense 带标签分支 | sparse / logits-only / 结构 / 尺寸；显式请求可拒绝 | kernel 与调用链，G06 |
| B23 F LM head BF16 前向与 FP32 dW 路径 | 🔵✅ | 🔵✅ | 🔵✅ | 🔵✅ | 🔵✅ | attention/dense.py:16/43/60/78 _fp32_head_weight_gradient/_bf16_head_backward/_HeadProjection/Linear，gpt.py:789 _project_logits | 合格 head 与 dtype | 共享输出投影，包括 active-only | dtype、布局与梯度需求 | BF16 trace 和梯度对照 |
| B24 F RoPE 缓存 | 🔵✅ | 🔵✅ | 🔵✅ | 🔵✅ | 🔵✅ | gpt.py:575/613/630/995 rotary helpers，attention/dense.py:93 apply_rotary_emb | 常规开启 | sin/cos 表共享，offset 切片 | 扩展位置、动态重建；eager 仍是通用逐算子 | 源码和算子路径 |
| B25 F R Triton SwiGLU | ✅ | 🔵✅ | 🔵✅ | 🔵✅ | 🔵✅ | gpt.py:118/141 MLP.gated_product → training_routes/swiglu.py:36 FusedSwiGLU | 默认 swiglu；满足训练 BF16 CUDA 条件 | gate/value 点运算融合 | eval、非 CUDA、编译中、布局或 SM 不符 | _swiglu 出现在 eager CUDA trace，独立 A/B 待验 |
| B26 F 架构型 QKV 合并投影 | 🔵❓ | 🔵❓ | 🔵❓ | 🔵❓ | 🔵❓ | attention/gdn.py:GatedDeltaNet，attention/dense.py:CausalSelfAttention | GDN 合并；常规 dense Q/K/V 分立 | 模型继承保持路径 | 架构决定；推理专用包装单列 | 源码 |
| B27 P U R BASE profile MoE grouped GEMM | 🟡❓ | 🔵🔻 | 🔵🔻 | 🔵🔻 | 🔵🔻 | gpu_profiles/moe.py:8/48 capability_reasons/configure，training_routes/grouped_linear.py、experts.py | BASE 合格 MoE profile | 安装 grouped kernels；后阶段共享专家数学和基本实现 | dtype/FP8/形状/拓扑；实例属性不随 checkpoint | MoE GPU 待验 |
| B28 B R MoE Triton combine/激活融合 | 🟡❓ | ❌ | ❌ | ❌ | ❌ | gpu_profiles/moe.py:48 configure → training_routes/moe_fusion.py:31/66 Combine/ReLU2 | BASE 合格 MoE profile | combine、ReLU² 专用算子 | dtype、路由、设备及并行限制 | 待 GPU 验证 |
| B29 B R MoE GEMM autotune | 🟡❓ | ❌ | ❌ | ❌ | ❌ | gpu_profiles/moe.py:48 configure，gpu_profiles/tiles.py | BASE 适用 profile | 探测适用 tile | 自动停用并报告，显式请求拒绝 | 待 GPU 验证 |
| B30 F R embedding dtype / FP32 master | 🔵✅ | 🔵✅ | 🔵✅ | 🔵✅ | 🔵✅ | gpt.py:396/663 init_weights/setup_optimizer，optim.py:1012 _compute_adamw，stage_optimizer.py:11 make_optimizer | BASE A/B/C，通用阶段保持可训练表 FP32 | 查表、compute cast 与 FP32 master 更新 | 模型存储和阶段策略不同 | 当前合成采用 C，其他对照待验 |
| B31 F Muon Newton–Schulz / 按形状批处理 | ✅ | 🔵✅ | 🔵✅ | 🔵✅ | 🔵✅ | optim.py:158/226/277/1069 muon_step_fused/_polar_iterations/_muon_graph/_compute_muon | 默认矩阵 Muon | 同形矩阵栈，分阶段编译和精度保护 | 严格复放、optimizer、精度和布局 | optimizer kernel 与更新实测 |
| B32 B 矩阵 AdamW 可选择 | 🟡❓ | ❌ | ❌ | ❌ | ❌ | training_cli.py:186 → gpt.py:663/730 setup_optimizer，chat_sft.py:404 | BASE 默认 Muon；可显式选择 AdamW | BASE 重分组；SFT 识别 AdamW 父代 | EP 或 Muon 专属选项限制；SFT 只允许 weights-only 初始化 | 源码与恢复回归 |
| B33 P U Muon NS 步数、GDN QKV 布局与 LR 组 | 🟡❓ | 🔵❓ | 🟠 | 🟠 | 🟠 | gpt.py:663/737 setup_optimizer，chat_sft.py:693/706，chat_rl.py:475，stage_optimizer.py:11 | BASE 5/whole，SFT 部分继承，其他阶段重建 | LR 分组规则改变实际 optimizer 输入 | 非默认父代优化字段仅从部分入口传入 | 源码，G05 |
| B34 F AdamW fused/foreach 梯度检查 | ✅ | 🔵✅ | 🔵✅ | 🔵✅ | 🔵✅ | optim.py:39/659/1012 adamw_step_fused/_check_and_clip_reduced_gradients/_compute_adamw | head/embedding/标量 AdamW | 编译更新、foreach norm、部分 FP32 计算 | strict eager 等；通用单卡另行 clip | profiler 与数值回归 |
| B35 F 累积后同步与 optimizer state sharding | 🔵❓ | 🔵❓ | 🔵❓ | 🔵❓ | 🔵❓ | optim.py:956/981/1158 _reduce_adamw/_reduce_muon/step，stage_optimizer.py:36/55 | torchrun data group；按参数分配 | reduce-scatter/all-gather 或小张量归约 | 不整除、参数所有权、DDP/FSDP 模式 | CPU/Gloo 回归，多 GPU 待验 |
| B36 B BASE block FSDP2 / 专用 DDP reducer | 🟡❓ | ❌ | ❌ | ❌ | ❌ | base_train.py:1369，distributed/fsdp.py:16/97，distributed/reducer.py:53 wrap_ddp | BASE 选择并行方案 | block shard、no_sync 或 bucket 通信 | MoE、learned norm、组配置 | 多卡待验 |
| B37 P EP / FFN sharding | 🟡❓ | 🟡❓ | ❌ | 🟡❓ | 🟡❓ | training_routes/parallel.py，distributed/planning.py:35，stage_train.py:297/775 | 显式拓扑 | 专家 ownership/dispatch 或单进程跨卡 FFN | online KD/DPO、hard sampler、冲突拓扑 | 多卡待验 |
| B38 P BOS Best Fit/有效 token 打包 | 🔵✅ | 🔵✅ | ⚪ | ⚪ | ⚪ | dataloader.py:752 tokenizing_distributed_data_loader_with_state_bos_bestfit，chat_sft_core.py:475 ConversationPacker | BASE BOS best-fit；SFT best_fit | 文档或对话填槽，保留 mask | 长样本、whole-doc、数据长度分布 | 入口回归和源码，真实利用率待验 |
| B39 P R BASE 预取进程与 H2D 双流 | ✅ | 🔵🔻 | 🔵🔻 | 🔵🔻 | 🔵🔻 | base_train.py:1493 → prefetch.py:240/285，stage_prefetch.py:133/171 | BASE Linux/CUDA；后阶段 16 槽，H2D 前提早交需显式配置 | pinned copy/事件，多路径队列 | 同步消费、源有限或队列空时重叠受限 | BASE 入口测试、预取微基准、trace，F09 |
| B40 P tokenization 与数据缓存 | 🔵✅ | 🔵❓ | 🔵❓ | 🔵❓ | 🔵❓ | dataloader.py:149/232 两种 Parquet cache，stage_train.py:277/475，tokenized_cache.py | BASE 批编码；后阶段缓存机制各异 | 文本/分词/数据加载 | 无命中、数据变化、在线 rollouts | 源码、fixture；真实语料待验 |
| B41 P 主机同步合并 / 延迟收数 | ✅ | 🔵🔻 | 🔵🔻 | 🔵🔻 | 🔵🔻 | base_train.py:2588–2615/2774，chat_sft.py:2471/2567/2620，chat_rl.py:825/899，stage_train.py:1220/1271 | 依诊断和分布式开关 | BASE 合并标量、event；后阶段仍逐组/步回读 | 非有限检查、rank 错误传播仍需边界 | CUDA API 归因与源码频率，F11 |
| B42 P R 外部 FA4 连续训练 | 🟡❓ | 🔻 | 🔻 | 🟡❓ | 🟡❓ | flash_attention.py:128/160/280/580 _check_backend/_load_backend/preflight_attention_backend/check_cached_attention_backend | 显式请求，需兼容代际和 flash_attn.cute | 训练前向/反向；无 KV append API | SFT packed 与 RL Engine cache 路线不兼容；命中场景须关闭不适用的生成 | 本机 SM89 不符合，待 GPU 验证 |

| 优化项目 | BASE | SFT | RL | RLVR | DPO | 实现位置及函数 | 默认配置 | 实际热路径 | 回退条件 | 证据 |
|---|---|---|---|---|---|---|---|---|---|---|
| P01 R Inductor Graph Trees | ⚪ | ✅/🔻 | ✅/🔻 | ❓ | ✅/🔻 | stage_graph.py:11/41/79 configure_stage_execution | 默认单 CUDA rank 尝试 | grad enabled、train、无 KV；外部 loss/step eager | 多卡、EP/FFN、eager-only、跳过或重新特化 | CUDA Graph API 与计数，F08 |
| P02 R SFT fixed-capacity sparse head | ⚪ | 🟡✅ | ⚪ | ⚪ | ⚪ | chat_sft.py:622/2452/2535 → gpt.py:802 _sparse_supervised_loss | capacity 0 | host 计数，topk/gather 固定投影容量 | 超量走 dense，容量过高无收益保证 | projection hook 和数值 A/B |
| P03 R RL --rl-active-only | ⚪ | ⚪ | 🟡✅ | ⚪ | ⚪ | chat_rl.py:845/857 → chat_rl_rollout.py:6 policy_logp | off | 精确 sampled mask，恢复损失形状 | 0 或全 active，平坦组跳过 update | GPU 与原生控制流测试 |
| P04 R RLVR --rlvr-active-only | ⚪ | ⚪ | ⚪ | 🟡✅ | ⚪ | rlvr_train.py:66 backward_group，policy.py:109/196 token_logps/policy_update | off | 普通 PG 或按高级路径抽取 action rows | 无效 action、零 advantage、额外目标 | GPU PG，PPO/GRPO 待验 |
| P05 R DPO chosen/rejected 批处理 | ⚪ | ⚪ | ⚪ | ⚪ | 🟡✅ | stage_options.py:66/140 → objectives.py:14/70 → preference.py:26 batched_preference_loss | off | 合并 trunk，active spans 一次 head，参考同理 | KTO、online、EP、MoE、与 cache 互斥；padding | CUDA A/B 及投影调用 |
| P06 R DPO frozen reference LRU | ⚪ | ⚪ | ⚪ | ⚪ | 🟡✅ | objectives.py:14/47 reference_score | 0 | 精确 token/mask/start/flat key | 淘汰、权重 revision、进程重启 | 固定重复命中上界，真实命中待验 |
| P07 U DPO flat completion CE | ⚪ | ⚪ | ⚪ | ⚪ | 🟡✅/🟠 | stage_objectives.py:7 _completion_nll，objectives.py:36/72 | off | 2D FP32 CE，避免 3D 转置路线 | KTO 自己执行 log-softmax | GPU A/B，KTO 旁路源码 |
| P08 U DPO 跳过 prompt logits | ⚪ | ⚪ | ⚪ | ⚪ | 🟡✅/🟠 | objectives.py:36/95 score/objective，preference.py:26 | off | 单条切 suffix，batched 总是按监督 span | batched 中此开关无独立作用；suffix 仍含内部无效位置 | LM-head hook 与源码 |
| P09 SFT 隔离/裁剪评估 | ⚪ | 🔵❓ | ⚪ | ⚪ | ⚪ | chat_sft.py:368/1391/1423，chat_sft_core.py:404 training_batches | 默认隔离，trim 可配 | 对话隔离、mask、评估 trim | 裁剪改变形状；隔离的语义必须保留 | 功能验证 |
| P10 RL Engine 批量采样 | ⚪ | ⚪ | ✅ | 🔻 | ⚪ | chat_rl.py:412 → engine.py:377/425/455/525 | 每 pass 受 device-batch-size 限制 | 共享 prefill，每步 D2H token | 多 pass 重算 prompt；RLVR 本地直生成 | 固定采样预算，见生成结果 |
| P11 RLVR 组 prefetched/worker | ⚪ | ⚪ | ⚪ | 🟡❓ | ⚪ | rollout/__init__.py:81/115 stream_groups/sample_group，stage_train.py:1170 | 0 组、1 worker | 同权重版本，按提交顺序消费 RNG | 线程争用或没有独立工作；禁止跨更新 | 程序语义测试；GPU 重叠待验 |
| P12 RLVR old/reference/多 epoch | ⚪ | ⚪ | ⚪ | 🟡❓ | ⚪ | policy.py:196 policy_update，stage_train.py:1159/1318 | PG 默认无 old；高级目标按需 | no_grad old/reference 与固定版本/候选 | clip/KL/critic 改变工作量 | 语义回归 |
| P13 CPT tokenized cache、overlap | ⚪ | ⚪ | ⚪ | ⚪ | ⚪ | stage_options.py:35/94，stage_train.py:475/963，tokenized_cache.py | 可选，其他阶段列不适用 | 文本窗、domain/replay、新启动复用缓存 | tokenization 和缓存身份变化 | CPT 原生 smoke，长作业待验 |
| P14 KD teacher/student active-only | ⚪ | ⚪ | ⚪ | ⚪ | ⚪ | objectives.py:120/148，teachers.py:project_positions | CPT/Distill 显式选择且需 teacher | host mask 选投影位置，两侧对齐 | mixture、跨 tokenizer、条件前缀约束 | 源码，实际 teacher GPU A/B 待验 |
| P15 KD top-k / response-only CE | ⚪ | ⚪ | ⚪ | ⚪ | ⚪ | objectives.py:150/159，stage_objectives.py:61/68 | 选择目标；response CE 须关图/无 teacher | 截断在 teacher projection 之后；response 可早剪 | top-k 目标不同，不能当精确 KL 性能对照 | response CE CUDA；top-k 源码 |
| P16 QAT 与低比特推理 | ⚪ | ⚪ | ⚪ | ⚪ | ⚪ | stage_train.py:343 → quantization/qat.py:Schedule，quantization/linear.py | 适用通用阶段可显式配 | QAT 与 INT4/INT8 推理独立 | fake quant 没有低比特训练 kernel 证据 | 待 GPU 验证 |
| X01 U FP8 Triton cast 未接线 | 🟠 | ❌ | ❌ | ❌ | ❌ | fp8_triton.py:39 cast_fp8，fp8.py:286 Float8Linear.forward | 正式 tensorwise 使用 _to_fp8 | 搜索无安装 cast_fp8 的调用点 | 层属性不存在，回到默认 cast | 源码与 FP8 实测，无 Triton cast 路径已接证据 |

目标入口未发现可启用的 FP16 autocast/GradScaler 训练、通用激活 checkpoint/recomputation、通用 fused LayerNorm 或 Linear CE 融合词表矩阵乘法。仓库在其他上下文中的分块、字段校验及推理算子没有计入 BASE 热路径。
