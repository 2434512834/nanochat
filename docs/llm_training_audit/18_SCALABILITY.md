# 扩展和并行

目标参数量不能由 depth 单独确定。需核算真实词表、共享参数、门控、专家总量与每 token 激活量。D32 约 1.76B 档有历史容量试验，不能说明任意 1B 已可正式放行。3B、7B、14B、32B、70B、100B+ 和更大 Dense/MoE 全流程均 NOT VERIFIED。runs/formal_scaling.json 中 D16/24/32/40 网格是试验设计，不能当作多机成绩。

|机制|状态|边界或建议|
|---|---|---|
|数据并行|PASS|StageGroup 复制式同步，真实双进程 CPU CPT|
|DDP|PARTIAL|有进程组和显式归约，不能当作全入口 DDP 包装|
|FSDP|MISSING|未见原生正式全链，优先复用 PyTorch|
|ZeRO|PARTIAL|部分状态分片，未整合完整 ZeRO 各级|
|Tensor Parallel|MISSING|优先评估 Megatron|
|Pipeline Parallel|MISSING|stage_pipeline 管理阶段，不切分网络层|
|Expert Parallel|PARTIAL|experts 和 formal_plan 有特定配置，部分组合拒绝|
|Sequence Parallel|MISSING|主链未见序列并行分片|
|Context Parallel|MISSING|切窗口不等于跨设备注意力|
|Activation Checkpointing|PARTIAL|recompute 可选，未覆盖所有路径|
|梯度累积|PASS|BASE 与 CPT 受测，按有效分母归约|
|参数分片|PARTIAL|部分专家，常规 StageGroup 复制|
|优化器分片|PARTIAL|optim.MuonAdamW 按 rank 分工，非全部优化器|
|分布式存档|PARTIAL|固定拓扑状态与完整性校验，缺重分片演练|
|数据一致性|PARTIAL|输入合同和 fair 计数已验，海量多源未验|
|随机状态|PARTIAL|CPU 重启逐位，异构多机未验|
|多机通信|NOT VERIFIED|进程组支持 Gloo/NCCL，部分启动器固定 standalone|
|故障恢复|PARTIAL|固定步恢复与阶段中止，跨节点故障未验|
|弹性训练|MISSING|缺在变更 world size 后恢复采样及状态的证明与主流程|
|显存预检|PARTIAL|模型估算与 D32 实测脚本，恢复峰值仍有风险|

下一项并行改动应先把优化器状态、RNG、采样游标和检查点发布边界做成可对照样例。双进程与单进程同全局有效批，比较 logits、梯度、更新、失败重试和训练顺序后再评估分片。见 [工程参考](04_GAP_ANALYSIS.md)。
