# 表三　关闭的优化

|类别|项目|本轮处理及调用点|重新启用条件|
|---|---|---|---|
|D|Fused Cross Entropy|SM80 Profile、ampere_base.sh 默认关，单卡计划显式 off。历史 D32 吞吐约 +0.04%，按测试噪声处理|保留 gpu_profiles/loss.py 与 softcap_ce.py，显式 --fused-ce=on，或多卡环境 FUSED_CE=on。先核对 softcap、词表、精度和完整训练配对收益|
|F|DSA + CUDA Graph|launch_text 和 SM80 缺省关闭，graph.graph_blocker 保留准入限制|兼容模型可显式请求。DSA 要有稳定形状、真实捕获和多次 replay 证据，前后向、恢复和文档边界通过|
|D|compile-projection、compile-rmsnorm|公共策略与 D32 计划关闭，execution.configure 不安装两种局部编译|兼容图路径按开关单项对照，计入首编和重编|
|F|compile-graph-model|BASE 解析默认 False，base_train 要求有效图|显式 --compile-graph-model 且满足图约束。常规图外 torch.compile 是另一条路径，本轮实测设 TORCH_COMPILE_DISABLE=1|
|C|Grouped GEMM、MoE Fusion、GEMM Auto Tuning|policy.resolve 对稠密自动关闭。moe.configure 直接返回零专家。关闭分组时附属默认项关闭，显式矛盾报错|兼容专家、Triton、形状、设备、top-k、分布式约束通过，调优要求至少两个有效候选|
|C|分块 Muon|默认 0，保留一套通用路径。64 无分配峰值收益，4 仅为容量备选|短预检可显式 4。禁用跨档恢复和正式长训，待完整批量数值、恢复和稳定性验收|
|B|mRoPE 兼容接口|普通纯文本不开多轴位置输入|有明确位置配置且接口兼容。其他 RoPE 变体独立选择|
|F|FP8、MX-QAT、研究注意力与非默认架构|不加入 D32 BF16 配方|独立数值、设备和质量门槛。保持原有专用实验入口|
|E|失效的倍数替换和 GDN 插桩|删除两份不可用实验脚本|原源码探针只适用其历史版本，当前使用独立数值参考和受控对照|

旧 A100/A800 合并前的脚本名仅可用于追溯历史。实验配置的显式请求若与精确续训冻结约束冲突，启动失败。未给出的选项按已存生效配置、设备 Profile 和项目缺省值解析。旧检查点没有记录该信息时不会推断曾启用的开关。

参考 [SM80 实测](../../实验报告/训练性能与显存/A800_VALIDATION_REPORT.md)、[图捕获限制](../../实验报告/注意力与推理/a25_dsa_graph_validation.md)、[历史分块](../llm_training_audit/muon_a800/README.md) 和 [本次对照](benchmark_results.md)。

