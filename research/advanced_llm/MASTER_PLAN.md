# Advanced LLM 研发计划与改动前记录

2026-12-24，WSL Linux。main 与新建 advanced-llm 的共同起点 f0e815ce9848344f1e67588c1712ff5cd92dbe56。另有 master 和 codex/pure-llm-governance。分支切换前后全量 porcelain 逐行相同。原有 78 项修改、2 项删除、105 个未跟踪项（目录折叠），暂存区空。只增加独立文件。原始语料、分词器、模型和 main 不动。依赖本机工作区与干净检出需分开验证。

本机仅找到先前指定的不带 (1) 后缀的 Excel。SHA256 9a1df646e12424ddf74b4082431ce7a5d0d54589b39148d5673be1865760257d，工作表开源训练项目 A2:F197 共 196 行六列逐值一致。[研究清单](../PROJECT_CATALOG.md) 和 [源码数据库](../sources.json) 复用，初筛 130、专项 64、深审 2。逐项深审仍须继续。`docs/审计/FULL_REPOSITORY_AUDIT.md` 与 [回归](../../实验报告/研究对照/REGRESSION_RESULTS.md) 仅供参考。核对规范 3.2 八份文档的范围，注意工具代答与纯生成分离。扫描 1321 个文件建立快照，清单 SHA256 ccb62e2d1361ccf259440c87049532acf3209d600eac0fa2d1dd1c5782efc7f4。解析 667 个 Python 文件中 4661 个类与函数定义，16 个 Shell 语法检查。旧交付清单内 3 个内容差异为 optim、training_stats、launch_text。环境 Python 3.12.3，torch 2.9.1+cu128，4060 Ti 16 GiB。

## 目标、根因及影响面

现有 runs → scripts.launch_text → formal_plan / training_cycle → BASE、MID、SFT、KD、RLVR、DPO 继续稳定运行。已证实 nanochat.attention.attention_class 对 GDN+QSA 写死四层周期，GPT 中混合缓存的提交取决于架构标签，原生 Dense 不暴露任意旋转宽度，RoPE 表预留 10 倍，不能当作训练长度。bench_dense_zh 限两层，probe_context 用已训练短模型扩展。未证明哪种分布更好，12K 的有效利用、商业模型差距、跨机收益均未知。

拟新增 advanced_llm 下配置、建模、位置、实验与评测模块，独立配方、tests/test_advanced*.py 与本目录实验档案。架构配置 → GPTConfig 校验 → GPT / Block / GatedDeltaNet / QwenSparseAttention / DeepSeekSparseAttention / SparseExperts / residual → 统一 CE、路由损失、裁剪、AdamW → 唯一检查点 → 重建 → KVCache 整段、分块及解码 → 独立留出题。web 与 reasoning 各自单独记录影响面。模型训练不链接网页工具，数据只读。实验版 checkpoint 不能交给旧版 loader。回退时保留档案，继续用原启动器。

## 风险和验收计划

1. CUDA 生命周期。单流同步边界和 Event 计时，避免用 CPU 时间替代。单卡独占测量，不能归因到 A100 或 A800。
2. 数值。FP32 参考、BF16 GPU，检测非有限目标/梯度/矩、零更新，观测分层激活与梯度，禁止改容差掩盖失败。
3. 训练。全窗口有效目标归一化、空监督拒绝、参数变化与学习率检查，真实中文数据与独立评测。新策略不改变原训练循环。
4. 生成。首尾、单步与超长，生成预算、终止、失败逐条保留，禁工具代答。
5. 缓存。稠密与稀疏、混合状态，分块和整段，拒绝缺失状态、越界和跨模型混用，观察真实算子。
6. 恢复。绑定完整配置、环境、代码、数据、分词器和进度，拒绝损坏、重复写、错配，连续与中断重启比对。
7. 数据。校验原表、样本哈希及跨集重复。未做近重复审计的训练不得晋级。文档输入只作不可信文本。
8. 分布式。单卡实验入口拒绝多进程误启，已有 Gloo、ZeRO、优化器另做回归，多卡 NCCL 与 EP 保持待验。
9. 性能。相同输入、词表、步数、种子和预算对照。结构变化报告激活参数和计算口径。实测前不作推荐。分支合并前须重做完整回归。

## 有序里程碑

复用清单、仓库地图与 Dense 实测 → 核对公开模型 → 分支隔离与按层实验 → 推理和文档 → 12K 原生训练 → 对照及配置搜索 → 长文本数据、32K、128K、256K、1M 各自新初始化 → 多卡。每一级都要同时有训练、生成、跨段检索和跨文档任务证据。若仅机制过关，保持当前级别。进度见 [PROGRESS](PROGRESS.md)。
