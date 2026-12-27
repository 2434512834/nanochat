# Nanochat 架构与上下文消融

## 实验设计

实验在 WSL2 的 RTX 4060 Ti 16 GiB 上运行，PyTorch 2.9.1+cu128。固定 SDPA、BF16、2 层、宽度 128、4 个 Q 头 / 2 个 KV 头、128 词表、batch=8、T=128、400 次 AdamW 更新、种子 3217、409600 个输入槽。A 使用审计时工作树的连续数据策略和 GPT 默认 L/native 字段。B 显式指定相同的 L/native 字段。C 从 B 启用文档隔离及配套的跨文档 BOS 标签保护。D 从 C 启用文档位置重置。E 从 B 加入最多 32 token 的重叠。提交版 BASE 的隔离默认对应 C 的语义。各组共用数据文件、初始种子、模型结构、更新次数和评估输入。使用统一输入槽预算时，E 的重复输入占槽，有效正文目标预算会相应变化。

训练集 2600 条和验证集 360 条由独立 RNG 取样顺序生成。任务是远端键检索、跨段落键归属及多轮键延续的合成代理。各组使用统一的连续、0 重叠验证流，验证 loss 含有效 BOS 目标，BPB 只计正文且每个正文 token 为一个 ASCII 字节。任务准确率用互异的后续生成样本，按最后答案位置的完整词表 argmax 统计。训练和验证按划分独立生成，简单模板及部分内容重复仍可能发生。

本对照实际调用 GPT、BASE Parquet loader 与 CUDA backward/optimizer。训练预算小、单种子、短序列，任务得分只能用来说明本实验分布。峰值为本进程 CUDA allocated memory。吞吐为热身 20 步后的输入槽/s，计入 loader 和 Python 调度，同时记录 CUDA Event 时间线。GPU 有其他活跃进程，各组消费不同形态的训练数据，吞吐差异不用于生产推广。

复现命令从仓库根目录在 WSL 执行。见 [实验脚本](../outputs/architecture_segment_audit_01a2b4db/ablation.py) 和 [核心源码指纹](../outputs/architecture_segment_audit_01a2b4db/source.sha256)。

```bash
PYTHONPATH=. OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python \
  outputs/architecture_segment_audit_01a2b4db/ablation.py \
  outputs/architecture_segment_audit_01a2b4db/ablation.json
```

## 变更及验收边界

本次代码补丁新增 `omitted_history_tokens` 与 `targets_with_omitted_history` 两个整数观测值。第一个按每续块对遗漏的正文前缀求和，同一前缀可在多次续块事件中累计。第二个只计正文训练目标。路径为 `dataloader.py:1239,1322–1327` → `base_train.py:1422–1432,2069–2077,2150–2167,2305–2312,2447–2452`。旧 checkpoint 缺这两个累计键时从后续更新才开始累计。数据配置指纹、token/cursor、目标、状态张量、loss 归一化和位置定义没有通过该补丁变更。

| 历史风险 | 关联与验证内容 |
|---|---|
| CUDA Stream / 生命周期 | 统计来自 CPU；复用 buffer 的 CPU/CUDA 边界测试。真实多 stream 未专项验收。 |
| 数值稳定性 | 新增 CPU 整数累计；CUDA A–E 检查更新，FA2 专测另列。 |
| BASE/MID/SFT/RLVR 训练语义 | BASE holdout 和目标计数、同批回放；SFT 打包定向测试。MID/RLVR 未运行。 |
| 生成和上下文边界 | KV、RoPE、请求长度和 chunked prefill 定向测试。 |
| KV/后端一致性 | CUDA 和 CPU 定向测试；稀疏、量化、连续批处理、长窗生产压力测试未全覆盖。 |
| Checkpoint 和完整性 | 统计进入原累计状态。loader 同批回放。旧隔离 checkpoint 的入口兼容性为独立阻塞项。 |
| 数据 / Tokenizer | 测试 0/非零 overlap、目标不重复及精确尾部重放。合成 ByteTokenizer 与生产 tokenizer 各自有独立验证边界。 |
| 分布式 / 优化器 | 复用数字集合通信，指标字段顺序一致。运行环境单 GPU，真实 NCCL 多 rank 未验收。 |
| 性能 | 各组测量 CUDA 时间线、端到端速度、峰值；统计补丁没有独立吞吐基准。 |

## 结果及最终状态

| 组 | Validation loss | BPB | 远距检索 | 跨段落 | 多轮 | 有效监督 token | 输入槽/s | 峰值 MiB | 计时秒（含数据） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A 当前默认 | 2.108919 | 3.042128 | 27/128 | 17/128 | 19/128 | 350952 | 61072 | 34.623 | 6.372 |
| B Full + Native | 2.108919 | 3.042128 | 27/128 | 17/128 | 19/128 | 350952 | 68500 | 34.623 | 5.681 |
| C B + 文档隔离 | 2.147170 | 3.030548 | 27/128 | 17/128 | 19/128 | 349333 | 69899 | 34.626 | 5.567 |
| D C + 位置重置 | 2.147170 | 3.030548 | 27/128 | 17/128 | 19/128 | 349333 | 66890 | 34.626 | 5.817 |
| E B + 32 重叠 | 2.157504 | 3.092465 | 15/128 | 17/128 | 14/128 | 348312 | 73678 | 34.623 | 5.281 |

完整 [JSON 证据](../outputs/architecture_segment_audit_01a2b4db/ablation.json) 含数据指纹及 CUDA Event 秒数。每组使用 SDPA，所有层窗口均为 (128, 0)，最后训练 loss 有限。LM head 最大绝对参数变化按 A–E 为 0.3990 / 0.3990 / 0.4390 / 0.4390 / 0.2475。

- A/B 的监督、质量指标和参数变化相同。相同配置下槽速波动约 12%，吞吐差异不宜归因于架构。
- C/D 屏蔽了 1619 个跨文档 BOS 目标，正文监督仍为 349333。C/D 在本次指标一致。C/D 的 BPB 略低于 B，含 BOS 的 loss 较高。公共验证保留的 BOS 目标属于连续打包任务，对 C/D 是未训练的目标类型。
- E 重放 50720 个输入 token，省略历史累计从 204160 降至 152160（约 25.5%），受影响的正文目标仍有 70000。有效监督比 B 少 2640，正文少 2603。训练前缀的答案键在长文档靠前位置，许多跨界键在 32 token 重叠之前，实验不能用来判定能覆盖先行词时 overlap 的收益。E 未提升这批任务成绩，当前证据不足以启用默认 overlap。
- 合成 128 槽、单种子只验证指定设置和近百 token 的依赖。生产语料的真正跨段理解与长对话、跨 2K/4K 或更长窗口学习能力均未验收。

### 回归与发布

- 第一轮 WSL 定向验证（计量补丁前）共 163 通过、2 跳过，覆盖 `test_document_boundaries.py`、`test_dataloader_resume.py`、`test_rope_cache.py`、`test_hprope.py`、`test_context_policy.py`、`test_kv_cache_gpt.py`、`test_chat_sft_core.py`、`test_sft_rendered_split_boundaries.py`。
- WSL 实际 FA2 2.8.3 环境执行 `python -m pytest -q -rs tests/test_fa2_train.py tests/test_attention_patterns.py tests/test_attention_blocks.py`，17 通过。覆盖 packed varlen FA2 的独立段、chunked 与 merged-graph 的 full 参考损失和梯度、四步更新，以及参考模式和块注意力。
- 追加 2048/4096 Native RoPE 机械验证，使用 `python -m scripts.probe_native_context --device cuda --verify-update --lengths 2048 4096 --output .../native_context.jsonl`。单头 MHA、BF16、实际后端 `fa2-torch`。两组梯度范数分别为 0.175648 / 0.124455，AdamW 参数参考最大误差为 2.98e-7 / 3.58e-7；KV 末 token logits 差均为 0。这个探针验证数值路径，质量结果仍来自 A–E。[原始 JSONL](../outputs/architecture_segment_audit_01a2b4db/native_context.jsonl)
- 真实 BASE overlap 测试在活工作树先后遇到 PyTorch 导入时 WSL 内存不足和源码归档检测到文件变化。随后复制源码至 WSL 临时目录重试，保持真实运行归档校验。
- 固定 WSL 副本上由 [测试脚本](../outputs/architecture_segment_audit_01a2b4db/test_snapshot.sh) 执行 `test_base_signal_resume.py::test_base_overlap_training`、`test_base_four_step_resume.py::test_base_four_updates_match_two_plus_two`、`test_engine.py`、`test_continuous_batch.py`、`test_sft_recipe_resume.py`，150 通过、1 跳过（SFT 进程级用例需显式启用）。BASE overlap 用例实测 checkpoint 和日志一致，四个行中缺失历史累计 36、受影响新正文目标 18。连续 BASE 四步与 2+2 比较权重、优化器和训练状态。
- 同一副本使用 `NANOCHAT_RUN_SFT_TRAJECTORY=1 python -m pytest -q -rs tests/test_sft_recipe_resume.py tests/test_chat_sft_core.py::test_resume_requires_matching_data_config_scaler_and_optimizer_policy tests/test_dataloader_resume.py`，44 通过。SFT 连续与进程中断恢复后模型、优化器及各 rank 状态逐项一致；旧隔离 SFT 的拒绝为当前显式契约；loader 的 0/1/3/4 重叠、隔离和 fair 组合均通过。
- 同一副本运行 `tests/test_base_four_step_resume.py::test_base_failed_resume_preserves_committed_steps`，1 通过。真实入口拒绝带旧隔离策略的测试断点，保留已提交的 checkpoint 内容。活工作树上的补充批次在固定副本验证后停止，未计入通过数。

计量补丁 **PASS WITH LIMITATIONS**，总审计状态 **BLOCKED**。工作树已确认的旧隔离 BASE/SFT checkpoint 精确续训及可选训练 CLI 缺口尚未关闭。生产数据、多种子长上下文训练及真实 NCCL 尚未完成。
