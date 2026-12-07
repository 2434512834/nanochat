# 中文 LLM 云端性能与正确性审计

基线提交 `6c42df2828f9131c2debaae5b930abc592a1960b`。验证环境为单张 RTX 3090 24 GiB、Python 3.11.12、PyTorch 2.9.1+cu128。云端工作目录为 `/hy-tmp/nanochat-smoke-6c42df2`。使用已核验 SHA256 的 LCCC-base。训练只使用独立的 train/validation 样本，官方 test 集保留。云机上找到的是上轮 2,048 词表的冒烟产物，未获得正式 13,000 词表产物。本文性能数字只适用于小模型。

## 路径与覆盖

| 范围 | 入口与验证 |
| --- | --- |
| 数据下载、清洗、统计 | `data/acquisition` → `data/base/profile_base_dialogue.py` / `prepare_base_dialogue.py` → `prepare_pretrain_data.py`。读取真实 LCCC，运行清洗模拟、近重复筛查、语义审核抽样并校验画像产物。转换后通过 tokenizer-independent full audit 与 tokenizer-bound P0 audit。该冒烟流程的污染参考使用独立的合成条目。 |
| Tokenizer | `scripts.tokenizer.tok_train`、`scripts.evaluation.tok_eval_gate`。小词表往返通过，真实中文验证文本的编解码基线见下。 |
| 训练、优化器、数据加载 | `scripts.base.base_train` / `scripts.sft.chat_sft` → GPT、损失、优化器及 `nanochat.runtime`。CUDA 各完成 3 步并验证保存，执行了模型、训练、数据门禁和恢复回归。 |
| RL | `scripts.rl.chat_rl` 从修复后 SFT 检查点加载，用独立的合成可验证奖励任务完成 2 次优化更新并保存检查点。 |
| LM Head、混合精度 | `nanochat/model/gpt_components.py`、`gpt_loss.py`。真实 token 梯度探针覆盖 FP32/BF16、三条 CE 路径、两次梯度累计，以及长度 1,024 下共享与独立 LM Head。极端 logits 由现有损失回归覆盖。 |
| 评测、分布式 | `tasks/loss_eval.py` 及 BASE/SFT 评测入口。用非连续张量和双进程 Gloo 复现与验证。真实 CUDA BPB 使用同一模型、Tokenizer、Parquet 固定批次对比。 |
| 推理、KV Cache | `chat/engine.py`、`chat/kv_cache.py`、`tasks/runtime_bench.py`。执行 SFT 检查点 SDPA 生成基线、CUDA dense/paged KV 等价回归。 |
| 导出、权重转换、部署 | `scripts/checkpoint/checkpoint_layout.py`、`checkpoint_materialize.py`、`checkpoint_export_plan.py` 与 `chat/serve_http.py`。由实际 SFT 检查点生成布局和 native 导出计划，覆盖物化与 HTTP 流式回归。生产目标的端到端导出与服务压测待验。 |

## 已确认并修复

1. **原始语料到分词器门禁不通。** 原 README 的普通转换保留原文本并产生 `reserved_token_strings_removed: false`。新增显式 `--clean-text`，复用归一化、Unicode 校验、保留协议字符串转义、去重和 manifest 验证。普通模式继续保留原始数据。修正 README 和认证语料测试夹具。真实 LCCC 转换、完整审计、分词器训练、BASE P0 门禁与 SFT 均通过。
2. **BPB 拒绝部分非连续张量。** 旧版对 targets 和 per-token loss 调用 `view(-1)`。改为保持目标张量布局，同时兼容 GPT 返回的一维 loss 和二维 loss。
3. **分布式 BPB 报告错算输入槽位。** 旧版用本 rank 槽位数乘 world size，两个 rank 分别有 6 和 3 槽位时报告 12 和 6。现对实际槽位求和，各 rank 都报告 9。BPB 仍按全局 NLL 与有效目标字节计算。槽位含 padding，监督 token 与有监督目标的行独立统计。
4. **已屏蔽目标可污染 BPB。** 旧版使用 `loss * mask`，被排除位置上的 NaN 或 Inf 乘零后仍是 NaN。改为显式置零，参与 BPB 的非有限值仍会反映在结果中。
5. **只看文件元信息会漏检同长度覆盖。** 云机回归过程中，源文件快速覆写后转换仍发布了旧快照。新增同长度、签名相同的确定性复现。`--clean-text` 在发布前自动复核源文件 SHA256，发现不匹配会拒绝发布。该复核增加一次顺序读取，普通保真转换可通过 `--verify-source-hash` 启用同一检查。

## 测量基线

| 测量 | 实测 |
| --- | --- |
| 同一训练后 BASE 检查点 BPB | 修复前后均为 3.1569655213 |
| BPB 延迟 | 4,096 输入槽位，4 次预热、16 次测试中位数。修复前 36.89 ms，修复后 36.28 ms。单轮测量不足以判定稳定提速。 |
| BASE 最后两步 | 8,515、10,448 输入 tokens/s，峰值 28.29 MiB，验证 BPB 3.431838 → 3.255837。最终检查点保存 0.08 s。 |
| SFT 最后两步 | 12,809、13,431 输入 tokens/s，5,554、4,565 监督 tokens/s，峰值 24.35 MiB，验证 BPB 4.459860 → 3.792542。 |
| 数据等待 | BASE 最后两步分别为 0.87、1.03 ms，SFT 分别为 0.81、0.71 ms。BASE 对应计算区间为 29.19、23.47 ms。 |
| Tokenizer | 332 篇、26,553 token，encode 25.26 ms，decode 1.60 ms，均为预热后中位数。 |
| 检查点冷加载 | 从磁盘加载小模型、Tokenizer 和权重并同步 CUDA 耗时 1.29 s。 |
| SFT 生成 | SDPA，64 token prompt、每条最多生成 16 token，3 次预热、10 次测试。batch 1/4 的整体生成吞吐为 422.18 / 1,539.48 tok/s，p50 为 37.2 / 40.6 ms。 |

操作符探针在 BF16、4×128、两次前后向下记录到 LM Head 权重同形状 `2048×64` 的 `aten::_to_copy` 4 次，合计约 12 μs GPU 时间，包含相同形状的转换事件，不能把它们全部归给前向权重转换。参数和梯度为 FP32，线性计算使用 BF16 激活路径，损失用 FP32 归约。现有 opt-in Linear autocast 缓存，在两次 2×1,024 前后向的这轮试验为 41.69 → 43.58 ms，峰值均约 80.57 MiB。保留现有默认精度策略。

真实中文 128 token 批次的 FP32/BF16 full、chunked、chunked_valid_only 均未复现 LM Head 梯度 NaN。1,024 token、两次累积、共享与独立 LM Head 的四种组合均通过，head 梯度范数约 0.497～0.729。未证明正式词表、长时间训练或多 GPU 场景不存在该问题。

## 调度、训练停止和恢复

- BASE 实测学习率倍率为 1.0、1.0、0.05。BASE 有按步或 token 更新边界的 warmup/warmdown，可配置 cosine。
- SFT 实测倍率为 0.8、1.0、0.0，采用线性 warmup/常值/线性 warmdown。当前配置的最后一次更新学习率为 0，验收吞吐包含该步。
- BASE 与 SFT 具有验证 BPB、patience、min_delta、best checkpoint 和更新前的非有限梯度检查。当前停止依据可围绕任务指标、最小训练步数、最长训练时间和诊断产物再作专项验收。
- CUDA BASE 使用真实 LCCC 语料在第 1 步写入检查点后中断，续训到第 3 步。与连续训练比较，权重和优化器状态逐元素完全相同，参数组、数据游标及训练合同一致。
- CUDA SFT 使用相同 LCCC 样本，以 `patience=1`、`min_delta=100`、每步评估强制验证早停分支。在第 1 步记录原因，写入 best 和常规检查点。这组阈值只用来验证控制逻辑。
- CUDA 回归 4 通过、2 跳过，跳过原因为本机没有原生 FA2/FA3。完整测试套件使用显式 `NANOCHAT_DTYPE=float32` 运行 CPU 路径，并由 CUDA 测试单独选择计算精度，得到 389 通过、4 跳过、102 子测试通过。直接在 CUDA 默认环境运行完整套件时，三项 CPU 用例因自动选择 BF16 与其 FP32 预期冲突。

## 后续验收

1. 以正式 13,000 Regex Tokenizer 和实际模型配置复测，单独记录 DataLoader、前向、反向、优化器、显存、GPU 利用率和推理 prefill/decode，使用多次独立运行估计方差后建立回归预算。
2. 使用双卡 CUDA 验证 NCCL/FSDP2 对照，包括空 rank、非整批 padding、数值和恢复一致性。当前双 rank BPB 证据来自 CPU/Gloo。
3. 继续验证正式评测集、全量 LCCC、长时稳定性、SFT 任务指标停止和目标格式导出部署。先确认调用方、动态入口和测试覆盖，再处理可疑冗余。

原始数据保留在云端 `data/`。运行和测量证据位于 `audit/PERFORMANCE_BASELINE.json`、`audit/long-grad.log`、`audit/inference.json`、`audit/bpb-before.log`、`audit/final-suite.log`、`results-audit/` 与 `run-audit/`。本次基线未产生正式模型效果或性能预算验收结论。
