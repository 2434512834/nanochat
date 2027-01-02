# BASE 独有、部分适配与后训练机会

分级依据见 [路线图](OPTIMIZATION_ROADMAP.md)。下列问题编号用于矩阵和报告。GPU 数据来自单卡小模型或单独的生成组件，未覆盖生产模型、真实数据吞吐和多卡的部分标记为待 GPU 验证。

## A. 仅 BASE 已接线

| 编号与阶段 | 位置、调用链与当前行为 | 根因、触发条件与影响 | 复现、建议与复用 | 风险、验证与证据 |
|---|---|---|---|---|
| G03，BASE → SFT/RL/RLVR/DPO | base_train.py:1195 → gpu_profiles/fp8.py:21 enable → fp8.py:202 _Float8Matmul；checkpoint_manager.py:938–974 由 GPT 配置与权重重建，四阶段没有执行转换。BASE 评估在 base_train.py:2186/2248 暂换普通 Linear | FP8 参数属于运行态转换。仅符合 BF16/CUDA/权重所有权/维度的 Linear 转换；绑权 head 不拥有独立 weight。RTX 4060 Ti 小模型 24.36 ms 对 12.82 ms；cast、布局转置、缩放与 GEMM 都有实际工作 | 运行 base:dense 与 base:fp8。可复用 BASE eligibility 与数值 preflight，放到 SFT 离线稳定形状先验证，避免贸然改默认 | P2，高源码与 GPU 证据。FP8 是数值策略变化，必须比较 forward/dX/dW、收敛、峰值、端到端和 checkpoint 恢复；RL 生成采样需单独验证 |
| G04，BASE → SFT/RL/RLVR/DPO | base_train.py:1075–1123 → attention/fa2_train.py:15 configure_training_layers → attention/gdn.py:68 或 attention/kernel_linear.py。gpu_profiles/runtime.py:27 设 local_4060_kernels；后训练加载没有对应 setter | 历史权重只恢复架构，非序列执行政策；GDN/KDA 可运行却走 scan/torch chunk 路径，DSA 专门路由只部分继承 | 选择 GDN/KDA/DSA 权重，在各入口按相同长度/精度做 profile_attention_call 与完整 backward；复用 BASE 按层能力解析以及分别验证 packed 和连续输入的 preflight | P1，源码高，实际 FLA/DSA 时间待 GPU 验证。须检查序列边界、短序列、KV、chunk state 及 dX/dW |
| G07，BASE → 后训练图路径 | base_train.py:1456/2535 → gpu_profiles/graph.py:66 GraphedTrainStep；stage_graph.py:41 包装训练 forward 是另一种实现 | BASE 已有 F/B capture、静态 IO、文档 offset buffer、累积与计数；后训练由 Inductor 负责分区。BASE 实测 157 次 replay，固定 shape 8.48 ms 对 12.82 ms；后训练差额不可直接套用 | 运行 base:graph 与三个 inductor 变体；需要此能力时先适配固定 SFT microbatch，复用静态 buffer 和监测设计 | P1/P2，GPU 小形状高。捕获仅 forward/backward 范围，不能把 optimizer、日志或在线生成塞进同图而改变边界 |
| G08，BASE → MoE 后训练 | gpu_profiles/runtime.py:8 → moe.py:8/48 capability_reasons/configure → training_routes/moe_fusion.py:31/66 和 gpu_profiles/tiles.py；后训练只有共同模型及部分 grouped 基础实现 | Runtime 安装 fused combine、ReLU² 和 tile autotune 未跟随 checkpoint。FP8、形状、设备与并行会禁用部分优化 | 基于同一 MoE checkpoint 在 BASE/SFT/RLVR/DPO 分别记录层属性、专家负载、grouped kernel 和峰值。直接复用能力检查，按阶段重做具体准入 | P2，源码高，收益待 GPU 验证。DPO 右填充可能改变 MoE 路由统计；分布式须验所有权及梯度一致性 |
| G09，BASE → 后训练并行控制 | base_train.py:1369 → distributed/fsdp.py:16/97，distributed/reducer.py:53 wrap_ddp；SFT/RL/通用阶段基于公共 Muon 分片规程 | 缺 BASE 同等 block FSDP2 及可选 DDP reducer。可受益于参数峰值下降或把通信发射提前，亦可能增加 all-gather | 需 ≥2 GPU，对照 custom DP/DDP/FSDP2，记录显存、NCCL timeline、每 rank 尾延迟和 resume | P2，源码高，多卡性能待 GPU 验证。不可直接跨 world size 读取 optimizer shards |
| G10，BASE → 其他阶段算子编译 | gpu_profiles/execution.py:4 → projection.py:4 install、rmsnorm.py:19 install，后训练通常用整模型 Inductor | BASE 局部编译和整体编译有准入组合，常见 profile 关闭。全图已融合时再包装可能增加分区 | 显式测相同模型、手工 graph 按算子逐一启用，看 kernel 数、编译时间、图边界 | P3，源码高，性能待 GPU 验证。只复用已证明可独立获益的包装 |
| G11，BASE → 矩阵 AdamW | training_cli.py:186 → gpt.py:663/730 setup_optimizer，chat_sft.py:404 拒绝 AdamW 父代的 Muon 状态 warm start | 四阶段无等价入口，AdamW/Muon 是算法选择及 checkpoint layout 变化；单卡速度不能预设 | 用同模型分别比较 optimizer 时间、状态显存及任务质量；共用构造器可复用，转换仅 weights-only 且显式 | P2，源码高，性能与训练质量待 GPU 验证 |

## B. 部分适配与 C. 配置旁路

| 编号与阶段 | 位置、调用链与当前行为 | 根因、触发条件与影响 | 复现、建议与复用 | 风险、验证与证据 |
|---|---|---|---|---|
| G05，SFT/RL/RLVR/DPO | chat_sft.py:693–748 → GPT.setup_optimizer，继承 BASE NS/GDN QKV/LR policy 的一部分；chat_rl.py:475、stage_optimizer.py:11 不传同类布局字段，阶段恢复读取各自状态 | 同样的模型权重可以带有非默认 BASE optimizer 元数据，RL 和通用阶段创建本阶段 MuonAdamW。保留算法允许的阶段 LR 差异 | 从非默认 NS/QKV 父代启动，比较 param_groups 与 state 形状。复用 GPT.setup_optimizer 和 BASE 协议校验，逐项暴露并处理 state 转换 | P1，源码及恢复回归高；优化器时间与质量待 GPU 验证 |
| G06，BASE/SFT/RL/RLVR/DPO | GPT.__init__:262 设置 fused_softcap_ce；GPT._training_loss:1185 在 dense targets 才调用 Triton；RLVR/DPO 经 stage_objectives.py:7 从 logits 算 CE，稀疏 GPT 经 gpt.py:802 走 projected CE | 实例设置和环境变量存在，但 logits-only 分支从不进入该 fused loss。融合变体使用不同统计量/目标接口 | 对照 base:dense/fused 与 SFT/RL sparse、DPO flat。复用 softcap CE 数学与 GPU 内核适配 unreduced/pair sums，分别校验 logits softcap | P1，运行及源码高。当前小模型 fused BASE 节省约 31 MiB，均值反而慢约 6%；不宣称默认开启必然提升吞吐 |
| G12，SFT/RL/RLVR/DPO | stage_prefetch.py:135/153/163/171，chat_sft_core.py:404 training_batches，stage_train.py:963 offline_batches | 默认可有独立拷贝 stream 与 CPU 队列，只有显式 NANOCHAT_PREFETCH_H2D=1 且 slots>0 才在 batches 提前下发下一批 H2D。RL 的 Transfer.stage 为同批提交并建立 wait | 运行 profile_stage_prefetch，再用正式入口 trace 求复制与 kernel 区间交集。复用 pinned buffer/事件、保持 Ring 光标和生命周期 | P1，源码高，微基准有 GPU，真实 overlap 与闲置待 GPU 验证 |
| G13，SFT/RL/RLVR/DPO | checkpoint_manager.py:909–974；stage_train.py:283/310，stage_options.py:87–89；SFT/RL 另有 saved precision 路径 | 通用 fresh 默认传 FP32 并允许覆盖父代计算 dtype，权重中的 BF16 张量可转换成 FP32。架构字段继承与 runtime 策略独立 | 对同一 BF16 parent 记录 effective precision、cast、kernel 和显存。复用 resolve_precision_policy、stage resume 限制与原生 BF16 参数 | P1，源码高，需真实质量或数值门槛。不能用 FP32 对 BF16 的时间差冒充等精度收益 |
| G14，BASE | fp8_triton.py:39 cast_fp8 → fp8.py:286 getattr(self, cast_fp8, _to_fp8) | 无生产安装点，当前只到默认 PyTorch cast；独立核不能计作 BASE 已适配能力 | 搜索 cast_fp8 赋值和调用；需要时先加隔离探针，验证极值、scale、向量尾部、梯度及内存 | P3，源码高，组件收益待 GPU 验证。统计列为 X01 |
| G15，DPO | stage_options.py:66–73 → objectives.py:70/72 → preference.py:26；KTO 单独调用 kto_feedback | batched 总是拼接监督 span，所以 skip_prompt_logits 在该路无独立效果。KTO 直接 FP32 log_softmax，flat_completion_ce 不可达；unbatched suffix 仍可包含工具/观测位置 | 记录组合选项与 projection rows；对不适用参数报告 effective policy 或拒绝，保持目标函数 | P2，源码/单变量实测高；禁止把邻接方案组成未经验证的默认组合 |

## D. 静默回退

G02（F01 至 F04）覆盖 BF16 SDPA 强制 Math、packed mask 对内核的约束和部分层的不同 backend。G04 覆盖全序列 FLA/DSA 运行态丢失。G07（F08）覆盖 Stage Graph 跳过、日志只表示请求与多形状重编译。G12（F09）覆盖拷贝 stream 和真实重叠之间的差别。G16（F10）覆盖容量、flat reward、LRU 及 active-only 条件。明示警告或异常的路径在回退表单列。

## E. 默认关闭且已观察到收益

| 编号、阶段 | 触发、命令与链路 | 实测收益和正确性 | 优先级、风险与验证 |
|---|---|---|---|
| G16，SFT/RL/RLVR | --sparse-lm-head-capacity、--rl-active-only、--rlvr-active-only；chat_sft.py:2452/2535、chat_rl_rollout.py:6、rlvr_train.py:66 | SFT/RL 的 head 每次 512→128 行；两者墙钟均值约 3%，小于或接近运行波动。RLVR 两次 256→64，共节省约 7.12 ms/update；首步梯度相对 L2 约 1.6e−6 | P1，热路径证据高，真实语料上验证命中率、action/forced/EOS mask 与 optimizer update 误差 |
| G17，DPO | --batch-preference-pairs → preference.py:26；--reference-cache-size → objectives.py:47；两者独立对照 | 每更新 policy/ref 各 2→1，投影按 96 active rows，30.44→19.25 ms。缓存热命中 30.44→24.38 ms，当前重复对是上界；首步参数误差、梯度和 loss 在 JSON | P0/P1，GPU A/B 高。采用长度分桶避免右填充抵消；对精确 tie、缓存命中/淘汰/模型 revision、KL 和 margin 校验 |

## F. 需要重新设计的迁移

- G01（RLVR）。BASE/SFT 用于示范采样的 Engine 缓存、prefill 和 phase observer 可以复用。RLVR 固定种子逐候选、终止预算、工具校验、提交 RNG 与奖励绑定都需保留。不能把共享 prefill 外推为相同种子经一次批采样仍有相同轨迹。
- G07（各阶段）。固定 BASE 形状的图不能直接覆盖 DPO 变长双序列、RL 采样/奖励和同步。先验证可捕获 policy 子区域和等价 loss，再评估输出、静态梯度及 reuse lifetime。
- G03/G06（各阶段）。FP8 改变计算精度，softcap CE 仅在一致的 softcap、temperature、mask、归约下才能复用。KTO、蒸馏 KL、PPO entropy 需要不同的充分统计量。
- G09（各阶段）。保留 DDP bucket 梯度平均、通用阶段 SUM 目标、RL 全局有效工作量归一化与分片 checkpoint 语义，再选择通信策略。

## G. 后训练独有机会

| 编号与阶段 | 位置、根因、条件 | 建议、复现及可复用代码 | 优先级、正确性与可信度 |
|---|---|---|---|
| G01，RL/RLVR | chat_rl.py:412 每个 pass 调 Engine；rollout/__init__.py:170 调 GPT.generate → gpt.py:1227 full prefix/每步 item；本地 RLVR 的 episode/verifier 串行默认 | 测同 prompt、多候选和相同预算。复用 Engine 缓存策略，在 RLVR 先接 per-candidate RNG 的共享 prefill/批解码，再验证工具、停止和 version；优先减少每 token 主机往返 | P0，源码和组件高。默认 RL 批量 KV 29.77 ms vs 同引擎 full-prefix 64.08 ms，种子输出 SHA 一致。RLVR 换单样本 Engine 反而 69.81→75.96 ms；该替换不能作为提速方案 |
| G02，所有阶段 | flash_attention.py:338/349；BASE/SFT/RL/通用阶段经同 helper，显式 sdpa 的 BF16 grad 选 Math。reference 的 no_grad 路径可走 PyTorch Flash | 使用 sdpa-flash、sdpa-auto 或 packed 兼容控制组，复用 preflight_attention_backend，记录每层 operator 和 Math 的语义差异 | P0，GPU operator 高。需要等边界、窗口、精度预算和实际收敛验证 |
| G18，SFT/RL/RLVR/DPO | chat_sft.py:2567/2620、chat_rl.py:825/869/899、rlvr_train.py:75、stage_train.py:1220/1272 逐批/组回读 | 复用 BASE 合并 telemetry 方式。用 CPU 已知奖励/计数做分支，把可延迟标量收成一次读回；保留错误屏障和必须的采样控制 | P1，源码高，CUDA API 已观察，生产等待占比待 GPU 验证 |
| G19，DPO/CPT/Distill | objectives.py:95/120；DPO 两支共享 prompt 但各自做 trunk，KD 可用完整 logits 后才 top-k | 避免重复冻结教师/参考 scoring；优先离线 ID+mask 强绑定 cache，再验证等价共享上下文梯度。复用 checkpoint identity 与 tokenized cache | P2，源码高；真实 cache 命中和内存收益待 GPU 验证，teacher 混合/字节目标必须保留原语义 |
