# 技术决策、实验优先级与适用条件

处置 A 表示本地有可用的同类实现，B 表示已有能力另有可试的实现改进，C 表示新增能力，D 表示当前硬件或任务不适合，E 表示保留本地已证实的特定优势，F 表示证据不足。A、E 只涉及指定性质。未跑的性能、显存、收敛或质量差异一律未知。定性成本不视作实测。

|优先级和来源|原理、差异与适用条件|成本与风险|结论和证据|
|---|---|---|---|
|P0 · [nanochat](projects/002.md) 混合优化器|CPU 零维超参减少形状重编译。旧版 CUDA eager lerp 需要标量重载。本地先算完系数再读主机值|低。没有设备端 item 同步，必须保留编译图和二阶矩精度|A。修复，两版 PyTorch 实跑。没有改 LR、分组或主权重格式|
|P0 · [OLMo](projects/009.md)、[DCLM](projects/042.md) 与 [Marin](projects/080.md)|分片和输入身份可重放。对话按完整监督签名去重，保留同问异答。验证按问题去污，精确分片重建 SQLite 索引|中。重复会改变样本权重，旧分片占磁盘。MinHash、SimHash 只作后续候选，未合入|C。新增 --exact-view，默认关闭。见 [故障和训练对照](../实验报告/研究对照/DATA_EXPERIMENT.md) 与 [全量结果](benchmarks/exact_view_v2.json)|
|P0 · [nanoGPT](projects/001.md) 与 [nanotron](projects/010.md)|有限窗口采样不等于恢复下一批。现有本地绑定 RNG、游标与检查点。按来源跨阶段累计消费仍待实现|中。重分片会改变来源边界。按同一数据 ID 先做单卡再做多 rank|E 当前精确续训，C 来源账本。见 [恢复试验](../tests/test_base_four_step_resume.py)|
|P1 · [GQA](projects/004.md)、[SDPA](projects/001.md)|减少 KV 头可缩小缓存。内核支持、掩码和形状共同决定实际速度。Flash、Math、Efficient、cuDNN 逐个强制选择|中。GQA Efficient 本机不支持，cuDNN 严格确定性被拒绝。MHA 与 GQA 参数量不同，禁止跨模型归因|A。MHA cuDNN+Muon 190673±9409 token/s，370.5 MiB，验证 BPB 2.75458。GQA Flash+Muon 168091±12653，367.4 MiB，2.75416。只在各自模型内比较，未固定后端|
|P1 · [混合优化器](projects/002.md) 与 [历史加速赛道](projects/099.md)|矩阵使用 Muon，词表和其他参数保留 AdamW。全 AdamW 用相同初始化与数据作预算对照|中。GQA Flash 全 AdamW 196067±2352 token/s，372.5 MiB，验证 BPB 2.79528。单个超参方案不能代表最优 AdamW|A。当前对照不支持换默认。详见 [42 轮基准](../实验报告/研究对照/BENCHMARK_RESULTS.md)|
|P1 · [中文分词实验](../实验报告/研究对照/TOKENIZER_EXPERIMENT.md)|同来源、同抽样、正则 BPE 13000 对 32768，验证 145568 对 142975 token。分词边界与中文空格密度有关|低。大词表增加投影和输出层开销，不能从压缩率推断质量。若改变旧模型需重训或迁移|F。仅加入独立脚本，保留两档用途。未用未训练的 SentencePiece、Unigram、WordPiece 或 Jieba 结果作定量比较|
|P1 · [SmolLM3](projects/121.md) 和 [Qwen4](projects/192.md)|先检原生高基数 RoPE 的短前缀一致、12K 分块预填充和缓存位置，再独立做 Partial、NTK、线性或 YaRN 对照|中。真实 2K 训练检查点经内存扩展，整段与分块末位 logits 最大绝对差 0.000977，显存峰值 1824.1 MiB。无长文能力结论|A 缓存路径，F 长度晋级。[12K 观测](benchmarks/context_12k.json)。128K、1M、NoPE、ALiBi 尚未验证|
|P1 · [DPO](projects/109.md)|成对序列合并前向可减少调用，须对齐不同长度、共享前缀、pad 和旧策略分数。现有数学目标已独立对照|中。批量翻倍可能增加峰值显存，需非对称长度和极短回答反例|B 候选。尚未引入成对批处理，详见 [算法审查](ALGORITHM_REVIEW.md)|
|P1 · [MiniLLM](projects/110.md)、[MiniPLM](projects/111.md)|在线采样校正与离线差分选样各有不同依赖。本地教师仅为已验证文本，不能推导同词表逐 token 分布|高。需经授权同样本双模型分数、来源、温度及独立能力集；避免重复引导验证答案|C、F。候选受分数数据不足限制。不得用 20 条教师回答代替独立能力评测|
|P2 · [llm.c](projects/003.md) 与 [Lingua](projects/096.md)|主权重可抵抗低精度更新吞没，WSD 可改变预算末端衰减。d6 本轮模型权重已是 FP32，无需另加副本|中。需控制总 token、峰值 LR、warmup、结束步、有效批量和正则化。不得以少数迭代判断收敛|A 保留 FP32，F WSD 形状候选。未对 Shampoo、Adafactor、Lion、Schedule-Free、分布式 Muon 作本地收益排序|
|P2 · [Megatron](projects/007.md)、[Mamba](projects/051.md)、[OLMo Hybrid](projects/134.md)|TP、PP、ZeRO、混合或线性层改变并行、内存与缓存状态。先用实际 Dense 形状作参照|高。通信、状态迁移和跨设备一致性未验证|D。MHA、GQA、MQA、MLA、GDN、DSA 与 Hybrid 必须分模型评测。FlashAttention 2/3、FLA、Triton、CUDA Graph、持续批处理和 KV 分页不由 SDPA 表推定|
|P2 · [OpenELM](projects/102.md) 和 [MobileLLM](projects/028.md)|逐层宽度、绑定输入输出、门控 FFN、前置/后置归一化和残差重排均改变参数量或训练分布|中高。须做等参数量、等训练预算的单变量消融。尚无 GeGLU 相对 ReLU²、SwiGLU 的本地证据|F。推迟更换默认架构。小模型优先指令、复制、反转、抽取、算术、分类、多轮和语言生成分项留出评测|

## 硬件和精度边界

- 工作簿、来源索引、数据、分词实验可离线在 Linux CPU 运行，最低 GPU 显存为零。不额外要求 CUDA 或编译分词器源码，需已安装项目依赖、PyArrow 和 RustBPE 扩展。全量精确视图需要最终文件、可恢复分片和临时 SQLite 空间。保留至少两份视图容量另加工作空间。
- 本轮 GPU 观测为 Linux/WSL 4060 Ti 16 GB，SM 8.9，推荐至少该实测容量；云端目标 SM 8.6 3090 24 GB。只报告峰值，未通过限额试验确定最低显存。CUDA 12.8 / Torch 2.9.1 为主基准，CUDA 12.4 / Torch 2.5.1 只做兼容性。无需外网或单独编译自定义 CUDA 扩展，默认 torch.compile 可能本地编译，另测非编译 BASE。原生 Windows 和其他组合未知。
- d6 的 CUDA 计算策略 BF16，TF32 允许。前反向算子会按实现局部提升精度。step 20 文件实查模型 43 个 FP32 张量，优化器状态 22 个 FP32 张量，不能因此推断所有临时算子为 FP32。梯度存储按参数 dtype，损失和范数重点核验非有限。FP16 需检查缩放及溢出跳步，FP8、INT8、INT4、QAT 和状态压缩未作为从零训练默认值。
