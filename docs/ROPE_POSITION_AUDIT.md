# RoPE 位置审计

| 项目与代码位置 | 默认、作用及容量 | 是否需要修改 / 验证 |
|---|---|---|
| Native，`training_routes/rotary.py:6–45,102–117`、`gpt.py:612–634`、`attention/dense.py:62–70,191–209` | 默认 base=100000、全维、factor=1。FP32 构造相位，cos/sin 转计算 dtype。沿用历史的负角旋转约定，Q/K 同约定。V 无旋转。 | 保持公式和权重契约；专项 RoPE 测试及 A/B。 |
| NR-HB-PR 采用的高基数部分旋转路径，`rotary.py:10–37,64–87` | 显式 geometry；`hprope` 省略参数时为 base=1000000、比例 0.5，实际运行以 checkpoint 绑定值为准。偶数旋转宽度单独生成频率，未旋转尾部直通。 | 保留配置及已验证方案。本次不外推到未验证长度。 |
| 连续位置，`gpt.py:914–975,977–1008` | 单次训练行使用 0..T−1，缓存以已写入长度 T0 接续。独立文档的 ID 只约束边界，RoPE 表按整行取值。 | 已删除段内位置重置。历史重置策略只用于识别无法精确续训的检查点。 |
| Linear / NTK / YaRN，`rotary.py:89–117` | 选配。Linear 除 factor；静态 NTK 用 `factor^(-channel/(dim-2))`；YaRN 按通道在原频和缩频间插值，额外 QK gain 位于 RMSNorm 后。 | 当前无证据支持修改。容量扩展不构成质量验收。 |
| Dynamic cache / mRoPE，`gpt.py:558–612` | 原生 legacy 空间为 10×sequence_len；QSA 动态表以较小初始表增长，上界不变。显式 geometry 可指定初始及最大位置。追加增长从旧长度开始计算，旧相位保持；mRoPE 各轴用显式索引及容量约束。动态分配与动态改变频率是两种行为。 | 保留专用路径。已覆盖部分增长和 cache 测试；极长和多 stream 见总报告。 |
| 长文档训练续块，`dataloader.py:1281–1325` → `gpt.py:965–1008` | 每行单独执行，不提供绝对文档 offset。续块前有合成 BOS，重放的同一原 token 可在其他行有不同行内位置。有效相对位置按实际输入；缺失的前缀无法参与注意力。 | 在数据级计量缺口。未发现需要改动 NR-HB-PR 的证据。 |

线性、NTK 和 YaRN 的驻留表、配置合法性、显式位置索引、请求策略与生成是不同限制层。实际动态结果见 [架构消融报告](ARCHITECTURE_ABLATION_REPORT.md)。

## 连续位置与独立文档边界

- 文本模型默认使用 `window_pattern=L`。普通训练行按 `0..T−1` 取旋转表，带 KV cache 的推理从缓存游标 `T0` 继续取表。
- BASE 打包产生的文档 ID 只在真实来源边界限制注意力和跨文档 BOS 标签。SFT 用相同的行内位置约定隔离独立会话，助手监督、padding 和条件等级分别由原有掩码与元数据控制。
- 已删除模型和 CUDA Graph 的重置参数、局部位置索引计算、训练和 BPB 的重置 CLI，以及旧 `experiments.packing_ab` 启动入口。独立文档保护及 FlashAttention 的计算分块各有独立用途。
- 旧检查点的重置字段用于识别旧训练语义。启用过位置重置的训练断点会被拒绝精确续训。权重加载仍按模型配置构建并使用当前位置策略。
- 五组架构消融的 A–E 共享同一对合成语料指纹，其中 D 才额外启用位置重置。该配置与原四组实验不同。LCCC DSA 的 `dsa_2048_new` 与 `dsa_2048_old_eager` 检查点也记录了相同的数据目录和验证指纹 `60b9663037a0bb0b02e0f38206d2ea9a0f28170f692948802c93e049e24f8893`。现有配置、日志和检查点元数据未能确认原四组 D 的新语料来源，本次保持全部语料入口。

## 源码变更计数

以下是当前目标文件相对 `1b6b0b7` 的新增行和删除行，计数包含工作树中这些文件的其他已有改动。

| 文件或入口 | 新增 | 删除 | 清理内容 |
|---|---:|---:|---|
| `nanochat/gpt.py` | 1 | 17 | 删除 `GPT.forward` 的重置参数、检查和局部位置重建。 |
| `nanochat/dataloader.py`、`nanochat/flash_attention.py`、`nanochat/attention/fa2_train.py` | 29 | 7 | 保留真实文档边界、固定长度打包和 FA2 计算分块，明确各路径的边界契约。 |
| `nanochat/gpu_profiles/graph.py` | 4 | 5 | 删除 `GraphedTrainStep.__call__` 的重置参数及其捕获状态。 |
| `scripts/training_cli.py` | 6 | 10 | 移除分段位置重置开关，说明独立文档和会话的边界策略。 |
| `scripts/base_train.py` | 26 | 41 | 训练、评测和诊断使用相同的连续位置语义。旧策略字段继续供续训核对。 |
| `scripts/chat_sft.py` | 25 | 16 | 会话边界 ID 接到训练和评测，移除会话位置重置调用。 |
| `scripts/chat_sft_core.py` | 6 | 3 | 在 `validate_resume_metadata` 中识别历史位置重置策略并拒绝精确续训。 |
| `eval/base_eval.py`、`eval/loss_eval.py`、`eval/eval_buckets.py` | 25 | 49 | 删除 BPB 和 SFT 评分中的位置重置输入。 |
| `runs/4060.sh` | 15 | 15 | 删除 YAML 重置配置的执行路径，旧重置字段会触发配置错误。 |
| 原 `experiments/packing_ab.py` 和共享 `experiments/packing_metrics.py` | 65 | 130 | 删除旧对照训练入口，把无位置开关的评分函数留给宽度与混合实验。 |

## 短跑验收

WSL2，RTX 4060 Ti，PyTorch 2.9.1+cu128，CUDA 12.8，FlashAttention 2.8.3。

| 命令或测试组 | 结果 |
|---|---|
| `pytest -q` 的定向组，覆盖文档边界、RoPE、MHA/GQA 数学参考、FA2、Engine、KV、BASE/SFT 实际中断续训和评测 | 357 通过，1 跳过。较早快照中 BOS-only 校验用例失败，当前源码的复测通过。 |
| `pytest -q` 的边界、稀疏注意力、BF16 sink、4060 启动配置和验收入口复测 | 75 通过。独立参考使用与打包目标相同的绝对 RoPE 位置，原有误差门槛未放宽。 |
| 精度补充测试及 CUDA 预取时序复测 | 14 通过。 |
| CUDA BF16 强制 SDPA Flash 与外部 FA2 对照 FP32 Math | MHA/GQA 输出相对 L2 误差最高约 0.1853%，Q/K/V 梯度误差最高约 0.3143%。改写未来 token 后，前缀输出逐位一致。 |
| NR-HB-PR 两步 BASE，SIGTERM 保存后恢复，与不中断训练对照 | 权重、优化器、RNG、下一批输入以及更新指标逐位一致。 |
| 第一次完整 `pytest -q --tb=short` | 6,780 通过、73 跳过、64 失败。 |
| 第一次全量的 64 个失败用例，修订后按 `pytest -q --tb=short --lf` 复测 | 64 通过。参考使用相同绝对位置，CUDA Graph 调用去掉旧参数，编译用例独立初始化缓存。 |
| 第二次完整 `pytest -q --tb=short` | 固定工作树快照，6,858 通过、73 跳过、0 失败，耗时 28 分 19 秒。 |
| 全量运行期间另行变更的 8 个文件，补跑 16 个关联测试文件 | 258 通过、5 跳过、0 失败，耗时 45.07 秒。覆盖注意力实现与参考、对话协议、优化器、训练质量及报告。 |

## 历史回归与验证范围

| 历史风险 | 本次验证 |
|---|---|
| CUDA 生命周期 | CUDA 预取时序、Flash/FA2 和 CUDA Graph 回归通过。 |
| 数值稳定性 | MHA/GQA 的 FP32 参考对照、BF16 前向与 Q/K/V 梯度、训练更新测试通过。 |
| 训练正确性 | BASE 和 SFT 短跑、中断恢复、SFT 助手监督与零有效目标相关回归通过。 |
| 采样与上下文边界 | 未来 token 与独立文档扰动检查、Engine 生成和 chunked prefill 相关回归通过。 |
| KV cache 与注意力 | KV cache、连续位置、同文档历史可见性、真实边界隔离和稀疏注意力相关回归通过。 |
| 断点与数据完整性 | BASE、SFT 恢复及 NR-HB-PR 短跑对照通过。无法确认原四组 D 的数据身份。 |
| 数据管线与 Tokenizer | 全量回归覆盖长文档续块、固定长度打包、目标掩码和 tokenizer。 |
| 分布式与优化器 | 已执行单卡、CPU Gloo 相关回归和优化器状态恢复。多卡 NCCL 未验证。 |
| 性能与代码质量 | 全量功能回归及差异空白检查通过。吞吐、峰值显存和耗时的正式前后对照未测。 |

结论为 **PASS WITH LIMITATIONS**。验收为短跑和回归测试，未进行长时间训练或长程质量外推。

## 配方残留与固定验收

- 基线为 `main` 的 `1b6b0b7` 及现有工作树。Text Lab 的两份在用配方由 `scripts.scaling_law.plan` 展开并交给 BASE 参数解析器。删除其中的旧位置重置键，保留原数据路径、`window-pattern=L` 和独立文档隔离。清理现行操作文档中的旧开关。
- 移除注意力基准报告中无调用方设置的 `reset_positions` 参数与字段。缓存基准回归的记录器现在允许训练 profiler 发起无 KV cache 的调用，原有缓存位置、容量、峰值与计时断言继续执行。历史产物及续训所需的 checkpoint 标记保留。
- [回归审计规范](regression-audit-policy.md#默认全因果-rope-的固定验收标准)加入连续 RoPE、同文档完整因果历史、独立文档隔离和 FlashAttention 分块等价四项固定标准。
- WSL 的 `experiments/text_lab/experiments/check_plans.py` 对 18 个任务完成实际参数解析和 meta 模型构建。RTX 4060 Ti 的 MHA 和 GQA 基准完成训练前后向、分块 prefill 和 decode，报告中已无旧字段。定向 `pytest -q -rs --tb=short` 执行 8 个测试文件，107 通过、1 跳过、0 失败。跳过项需要用户提供 LongBench 数据。本轮未重跑全量或执行正式训练。
