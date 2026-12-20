# DSA 2048/4096 性能实验 v1

## 实验设计

实验类型为 EXPERIMENT。使用单卡 WSL、RTX 4060 Ti、BF16、Base 训练入口 scripts.base_train、真实 data/base Parquet 分片、文档隔离、固定种子 2026。两组均从同一份多 KV 头 DSA Base checkpoint 载入模型与配套 tokenizer，继承结构、Top-K 与索引头。当前这两个输入尚未绑定。目录内未发现数据 manifest，本次计算的逐文件 SHA256 和汇总算法记录在 environment.json。

| 用例 | 序列长度 | 单卡 microbatch | 梯度累积 | 每步输入 token |
|---|---:|---:|---:|---:|
| dsa_2048 | 2048 | 2 | 2 | 8192 |
| dsa_4096 | 4096 | 2 | 1 | 8192 |

有效工作量验收还需记录实际训练目标数、文档边界和 padding。比较时使用相同文档顺序、相同 token 区间及一致的 loss mask 规则，保存每步样本指纹。两组都计划预热 5 步、正式测量 15 步，另采一个完整 profiler 步。配置解析及计划 token 算术已校验。

## 权重核查与停止原因

仓库内 base_checkpoints 路径下检查了 70 份 meta 文件，未找到声明 DSA 的模型。外部 local-dialogue-d4 是另一种注意力配置。outputs/paired-posttrain 下的 DSA 索引器权重含 indexer_parent 和专项训练设置，例如 index-confirm-201-trained；这些记录不能确认其为目标类型的 Base 权重。历史 DSA Base 日志指向已清理的临时目录。WSL 用户目录及 /tmp 的 Base 元数据检索亦未找到可核实的匹配项。相应 tokenizer 指纹无法与 Base 权重绑定。

两项运行均标记 NOT_RUN，采样次数 0。实际分支、chunk、候选数、张量形状、内核调用、时间与显存均无观测值。无法排序瓶颈或估计 SDPA 反向、Gather、Top-K 和 Mask 的整步占比。尚无法判断两种长度是否需要不同优化。本次没有依据提名三个优化位置或建议开发专用内核。

## 后续采样和验收设计

取得配套输入后，先确认权重、结构、tokenizer、数据指纹和加载状态一致，并记录实际训练参数。以 Base 入口运行，分开采集同步整步墙钟、CUDA Event 区间和 profiler trace。记录索引投影、评分、选择、K/V 收集、掩码、SDPA 前反向、反向重算、优化器的调用数、设备活动、CPU 发射和峰值显存。按实际张量形状与设备内核确认路径。融合阶段无法从 trace 单拆时报告合计，重算的子内核只归属一次。仓库 profile_full_attention 使用合成 build_case，可复用采样方式。

SelectDSA 可在受支持的 BF16 CUDA 选择器形状上融合评分后的选择；IndexedMQA 针对单 KV 头；SelectedBiasGradient 针对特定多头形状的偏置梯度。运行时应核验触发条件、实际调用次数和耗时，再决定是否复用或调整。后续候选按两种长度比较固定选择下的输出、Q/K/V 与索引器梯度、参数更新、32 步真实训练及 checkpoint 恢复一致性。用无 profiler 的配对整步 tokens/s、波动和显存验收实际收益。

[实验 YAML](../configs/experiments/dsa_performance_v1.yaml) · [环境及数据指纹](../outputs/dsa_performance_v1/environment.json) · [实验状态](../outputs/dsa_performance_v1/experiment_config.json)
