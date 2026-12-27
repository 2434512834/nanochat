# 注意力和位置编码数值验证

专用 CUDA 测试对同一组张量比较 SDPA、外部 FA2 和 FP64 参考。覆盖 MHA、GQA，FP32 SDPA、BF16/FP16 SDPA 与 BF16/FP16 FA2，三个种子和 32、128、512、1024、2048、4096、8192、12288 token 间隔。保留足够实际 KV 位置容纳最大受测距离。早 query 只允许读远处目标，后 query 可读新插入的强干扰值。记录输出及 Q/K/V 梯度最大误差，共 240 个形状/后端/种子组合。该测试检验位置可达和未来不可达。

最终矩阵 240/240 满足检索/因果断言和数值阈值。受控输入相对 FP64 的输出最大绝对误差约 1.50e-8，Q/K/V 梯度最大绝对误差约 4.06e-6。这是控制样本的结果，覆盖普通随机张量和非饱和梯度的证据由现有后端回归补足。

FA2 packed varlen 用真实文档边界。FA2 chunked/merged 路径的 query 块读 `K/V[:end]`，以全量 FA2 为损失和梯度对照。Native 和高基数部分旋转使用现有参考测试，完整前向、逐 token 与分块 KV 由 targeted 回归覆盖。当前生产 GPT 已移除文档位置重置参数，D 组 reset 仅在实验脚本的注意力入参上生效。NR-HB-PR 的频率、旋转维数和缓存没有由本次变更修改。

系统只有一张 RTX 4060 Ti。FA3 等不适用后端没有用于放行，NCCL 多卡、所有 CUDA Graph/编译/融合组合及异常输入的完整笛卡尔积尚未验收。

现有 Native RoPE 探针在 2K、4K、8K 通过首步 AdamW 与 KV 验证。12K 默认编译路径在随机种子 42 的同一参数位置重复超过既有 FP32 参考阈值，最大绝对差 1.0573422e-7，绝对阈值 1e-7；探针在比较 AdamW 时停止。强制 eager 对照通过同一参考及 KV 比较，末位 logits 差为 0。

失败点的衰减后权重与更新量约为 −0.6921134 和 −0.6925542，相减后接近零。用实际保存的 AdamW 矩重建原 FP32 参考，得到同一个参考值；用独立 FP64 首步闭式计算，编译值与数学参考的绝对差为 1.17e-8，原 FP32 参考与 FP64 的差为 1.17e-7。证据支持相消条件下的 FP32 舍入差异。原编译门禁仍为 FAIL；优化器、参考和容差保持原样。[失败元素和参考中间值](../outputs/history_repair_01a2b4db/current-v2/native_update_detail.json)

[2K–12K 原始探针](../outputs/history_repair_01a2b4db/current-v2/native_physical.jsonl) · [12K 编译复现](../outputs/history_repair_01a2b4db/current-v2/native_12k_default.json) · [12K eager 对照](../outputs/history_repair_01a2b4db/current-v2/native_12k_force_eager.json)

[最终逐项 FP64 原始记录](../outputs/history_repair_01a2b4db/current-v2/numeric.jsonl) · [现有后端定向测试日志](../outputs/history_repair_01a2b4db/focused.log)
