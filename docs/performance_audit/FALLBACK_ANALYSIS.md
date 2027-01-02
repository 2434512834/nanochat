# 回退、旁路与失败条件

## Attention 及精度

| 编号 | 触发与实际后端 | 类型及证据 |
|---|---|---|
| F01 | flash_attention.py:338 _training_sdpa 在 CUDA BF16、grad enabled、有梯度输入时显式固定 SDPBackend.MATH。flash_attention.py:349 将 sdpa 与 sdpa-auto 分开。SFT 的 packed mask 由 gpt.py:1000–1021 和 flash_attention.py:426/481 构造，显式 Flash 路径拒绝该 mask；GQA 的高效内核还要满足头组支持。 | **确定性策略**。两步 profiler 中 BASE 与 SFT 连续/packed 分别各有 4 个 Math operator。DPO actor 8 个 Math、冻结 reference 8 个 PyTorch Flash operator，均在同一个设置为 sdpa 的实验里。配置和运行时算子因此必须分别记录。 |
| F02 | flash_attention.py:187 resolve_attention_backend 把 auto 映射到 sdpa-auto，显式 FA2/FA3/FA4 才加载扩展。GQA/BF16 硬件、head_dim、二进制及相关依赖由 118/155 检查。 | **自动选择**与**显式拒绝**。两项显式 FA2 A/B 均报 No module named 'flash_attn'。该错误不是 FA2→SDPA 静默桥接。FA3 检查允许部分 8.x/9.x，具体 cache/kernel 命中待验证。 |
| F03 | chat_sft.py:323 传 packed_attention，默认 isolate_conversations=1。chat_sft.py:373–376 在隔离策略下切换部分不支持的已加载后端。GPT packed FA2 路径用 varlen 和 offsets；混合层可能使用独立的 GDN/QSA mask。 | **显式拒绝、提示或按模型分派**取决于请求和加载顺序。可用配置下预检真实 F/B。跑 packed SDPA 和 packed FA2 时必须保持相同文档 ID。去掉隔离会改变目标。 |
| F04 | gpt.py:1019/1087、attention/gdn.py:68/118/138、attention/dsa.py:80/118/143、attention/qsa.py:318–376。全序列 backend、输入长度、训练或 KV 状态、稀疏预算与模型结构可把层送往不同实现。局部 4060 优化只在 gpu_profiles/runtime.py:27 按 BF16、无 FP8、单卡且非独立文档设置。 | **按层替代**。架构配置继承，但层运行态需要主动恢复。QSA 的规范化配置能继承，FLA 和 local_4060_kernels 未找到后阶段等效配置器；有 GPU 的稀疏变体待验。 |
| F05 | checkpoint_manager.py:909–974 重建 GPT。stage_options.py 定义通用阶段 FP32 默认，stage_train.py:283/310 以新的 precision_policy 加载。gpu_profiles/fp8.py:35 disable_fp8 只在 BASE 验证/生成临时替换模块。 | **策略覆盖与运行态缺失**。通用阶段父代 BF16→默认 FP32 可转换权重，SFT/RL fresh 和 resume 各有绑定；后阶段没有重新安装 BASE FP8。监测转换后 dtype、Tensor Core kernel 和有效参数策略。 |

## Loss、图、数据与分布式

| 编号 | 触发与切换 | 类型及证据 |
|---|---|---|
| F06 | gpt.py:1185 的 fused CE 需要 train、CUDA、int64 同设备、形状 0<positions×vocab<2³¹、合适的模型 profile 和 reduction。gpu_profiles/loss.py:27 的显式要求会失败；默认被 runtime 条件裁决。gpt.py:802 sparse、stage_objectives.py:7、objectives.py:36 logits-only 另走 CE。 | **自动替代/显式拒绝/绕过**三种均有。BASE dense/fused 核已实测。RLVR/DPO 的 logits-only 路径绕过该优化。高显存目标还要检查 FP32 logits 与跨步保留。 |
| F07 | graph.py:38 阻止分布式、FP8、Continual、动态 IndexCache、某些混合注意力或不合格 MoE；gpu_profiles/runtime.py:42–54 对 ≤3 microstep 的短运行限制。graph.py:216 检查 shape/dtype/device/stride/divisor/offset 容量。 | **自动降级或显式失败**。默认尝试失败可退 eager，要求图时不能降级。固定形状合成实验 capture 1、replay 157、fallback 0。调整布局/形状用单测验证回退与诊断，不能把 157 当生产步数。 |
| F08 | stage_graph.py:11/41/61/79 拒绝多 CUDA rank、EP/FFN 分片或 eager-only 功能，eval/no_grad/cache 绕开编译；显式 Inductor 模式检查 cudagraph_skips。dynamic=False 对 DPO 256/224 触发 shape guard。SFT 自动图不可用时在符合条件下用普通 compile；RL/通用阶段默认回 eager。 | **按运行区域绕开**。SFT/RL/DPO 小型训练 trace 有 cudaGraphLaunch，三行 graph break=0、Inductor skip=0。DPO 日志可见一次不同长度的模型重编译。生产数据分布、多卡与动态结构待验。 |
| F09 | stage_prefetch.py:21 默认 CUDA 16 槽，Linux ring 不可用退 CPU 线程；Transfer 默认可用独立流，但只有显式 NANOCHAT_PREFETCH_H2D=1 才向下一批提前提交。RL 当前 rollout 的 Transfer.stage 同批 submit→wait。BASE separate stream/pinned buffers 在 prefetch.py:285 起。 | **可用路径不保证重叠**。独立预取工具在本机 A/B/C 的 input-gap span 分别约 0.357/0.809/0.002 ms，C 的 host wait 约 0.701 ms。分开归因，需真实 trace 判断 overlap；两个指标使用不同计时边界。 |
| F10 | SFT chat_sft.py:2452 以 host count 判断 capacity，过量 dense；RL 只对混合奖励有有效 action 的组更新，零/全 active 的 head 用 dense。RLVR zero advantage 不训练。DPO batching 校验 online/KTO/EP/MoE/cache，LRU 受 key/revision/容量约束。 | **语义退路与数值保护**。GPU 布局/投影 hook 与回归验证。只对相同有效 token、样本和优化器更新次数比较；flat reward 不能算作快速 update。 |
| F11 | BASE base_train.py:2446/2596/2615/2774 取有效计数、loss、同步 event，分布式或 profiler 特别同步。SFT chat_sft.py:2471/2567/2620 有归约读回、每步 finite 检查和 synchronize。RL chat_rl.py:825/869/875/888/899–911 每组取 min/max、每 policy pass 日志及逐指标 item。RLVR rlvr_train.py:75 loss 条件，stage_train.py:1220/1272 有逐样本 finite gate、CUDA step 时钟。DPO 与通用路径共用。 | **同步分类**。采样 token 和停止条件、跨 rank 错误传播属于逻辑/正确性依赖；计时 synchronize 单列；已知 CPU 奖励重复回读和日志可合并。合成 trace 的次数/累积时间见 GPU 表，正式入口每步等待分布待 GPU 验证。 |
| F12 | optim.py:933/956/981/1148 按参数形状和 rank ownership 选择 reduce-scatter/all-gather 或 all-reduce；stage_optimizer.py:46 校验 shard layout/world size；BASE FSDP2/DDP 各自有 topology admission。 | **拓扑选择/拒绝**。已运行 CPU/分布式功能回归，只有一张可用 CUDA 卡。NCCL overlap、rank 负载和多卡显存峰值待 GPU 验证。 |
| F13 | gpu_profiles/moe.py:8/48、runtime.py:13 自动保护 grouped GEMM、fused combine 和 tune。配置可能在 profile 层为 on，实际因 BF16/设备/幅度/布局/并行策略被关；显式要求可拒绝。 | **profile advisory**。有效 flags 和 kernel trace 应同时收集；本机未测试 MoE 实际吞吐。 |
| F14 | X01 FP8 cast 无 call-site；DPO batch 路径始终按 active span，跳过 prompt flag 无额外作用；KTO 的 F.log_softmax 不访问 flat CE。 | **配置旁路**。逐项验证条件见 G14/G15。统计包括 BASE 对照项和后训练附录，避免把同一条旁路在四阶段重复计数。 |
