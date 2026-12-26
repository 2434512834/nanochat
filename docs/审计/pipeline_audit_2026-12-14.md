# 分词器 → BASE → SFT → 推理审计（2026-12-14）

2026-12-15：以下 7 项已完成修复与优化，实施及验证见[优化记录](../变更记录/pipeline_optimization_2026-12-15.md)。下文保留优化前的定位与证据。

审计当前 `D:\Python\nanochat` 工作树：HEAD `29926fc` 加已有未提交修复。上一轮报告中的 7 项问题已经修复，本报告不重复计算那些问题。本轮只读检查源码，新增本报告，未修改训练或推理实现。

重点检查学习率、监督目标归一化、溢出处理、重复 I/O、重复张量计算和推理开销。Python 复现均在 WSL Linux 中运行；性能数字只代表注明的最小场景，不代表正式训练或整段评估的提速比例。

## 结论与处理顺序

确认 **6 项 P2、1 项 P3**。建议先修学习率两项，再处理数据侧的重复全量读取和推理热路径。

| 顺序 | 环节 | 问题 | 已确认的影响 |
| --- | --- | --- | --- |
| 1 | BASE → SFT | Smear/Backout 学习率硬编码，绕过批量缩放和配置 | 总批量 512 时，该组相对统一缩放口径偏高 32 倍；四种可配置 LR 全为 0 时仍更新 |
| 2 | SFT | 有限 Epoch 调度用有效提交数除以原始行数 | 60% 行被拒绝的真实训练中，所有更新均未进入 warmdown |
| 3 | BASE 数据缓存 | 每次验证重新校验整个 train/val/test 源与缓存 | 小验证预算仍触发与完整训练语料规模成正比的读取 |
| 4 | BASE 来源追踪 | 大行组超过缓存上限后，逐文档重新解码整组元数据 | 65,536 行组、8 文档复现中约慢 19.9 倍 |
| 5 | 分词器 | 零有效语料仍发布成功的 tokenizer | 请求 13,000 词表，空数据训练 exit 0，发布仅 265 个 ID 的字节词表 |
| 6 | 推理 | 贪心模式仍执行两次 top-k 和完整候选排序 | CUDA 采样部分约 493 μs，对照直接贪心约 169 μs |
| 7 | SFT 验证 | 仅统计 EOS 准确率，却对所有位置求词表 argmax | 1024 个位置仅 2 个有效统计位置，其余结果全部丢弃 |

## 1. [P2] Smear/Backout 参数组不受统一学习率配置与批量缩放控制

位置：[gpt.py:536](D:/Python/nanochat/nanochat/gpt.py:536)，关联 [base_train.py:873](D:/Python/nanochat/scripts/base_train.py:873)、[base_train.py:892](D:/Python/nanochat/scripts/base_train.py:892)。

BASE 为 embedding、unembedding、scalar、matrix 四类学习率应用 `sqrt(B / 524288)`。但 `setup_optimizer()` 将 `smear_gate.weight`、`smear_lambda` 和可训练的 `backout_lambda` 放在硬编码 `lr=0.2` 的组中，不消费 `scalar_lr`，也没有独立的配置入口。该组会乘后续日程倍率，但峰值没有得到批量缩放。

WSL CPU 微型模型的真实 optimizer 结果：

| 全局批量 B | 批量倍率 | resid LR | x0 LR | Smear/Backout LR |
| --- | --- | --- | --- | --- |
| 524288 | 1 | 0.005 | 0.5 | 0.2 |
| 512 | 1/32 | 0.00015625 | 0.015625 | 0.2 |
| 8 | 1/256 | 0.00001953125 | 0.001953125 | 0.2 |

以参考峰值 0.2 应用相同批量倍率，B=512 对应 0.00625，当前值高 32 倍；B=8 时相对差距为 256 倍。另将四种可配置 LR 全设为 0，执行一次真实 `MuonAdamW.step()` 后，上述三个参数仍发生变化。

SFT 从 BASE 的 `optimizer_group_initial_lrs` 继承峰值时，也会继承这个值，再乘 SFT 的初始化倍率。降低 `--scalar-lr` 不能控制这一组。

建议：为该组提供明确的峰值 LR，并统一施加 BASE 的批量倍率；保留参考配置的历史峰值 0.2。恢复旧检查点时应尊重已冻结的峰值与日程，不能静默改变精确续训轨迹。

## 2. [P2] SFT 默认有限 Epoch 模式在有拒绝行时丢失学习率衰减

位置：[chat_sft.py:1815](D:/Python/nanochat/scripts/chat_sft.py:1815)，关联 [chat_sft.py:1543](D:/Python/nanochat/scripts/chat_sft.py:1543)。

默认 `num_iterations=-1` 时，日程进度是 `committed_examples / len(train_dataset)`。分子只包含有效提交样本，分母却包含空答案、首个完整回答放不下等被拒绝的原始记录。训练结束条件则认可 `committed_examples + rejected_examples == len(train_dataset)`。

默认 `warmdown_ratio=0.5` 时，若拒绝率达到 50%，结束时进度仍不超过 0.5，整个 Epoch 无法进入 warmdown。较低拒绝率也会让衰减在未完成时提前结束。

WSL 真实 SFT 入口复现：微型 CPU GPT，原始 train 10 行，其中 6 行空答案被拒绝、4 行有效，有限 Epoch、`save_every=1`。训练正常退出；4 个保存的 optimizer 中，全部 10 组的 `lr / initial_lr` 每一步都是 **1.0**。临时产物保存在 `/tmp/nanochat-sft-lr-audit-zf_a2lin`。

同样 4 条有效记录的核心对照：

- 加入 6 条拒绝记录：倍率 `[1, 1, 1, 1]`，终点进度 0.4。
- 只保留 4 条有效记录：倍率 `[1, 1, 1, 0.5]`，终点进度 1。

建议：使用与实际训练预算一致的进度口径。可预先确定有效条目数，也可使用正确反映 Epoch 消费情况的进度；必须处理拒绝行及预取边界，避免把尚未提交的预取进度提前计入。日程修复需绑定版本，防止旧续训悄然更换配方。

## 3. [P2，性能] 每次周期验证重复校验完整 Token 缓存

位置：[token_cache_reader.py:100](D:/Python/nanochat/nanochat/token_cache_reader.py:100)、[token_cache.py:171](D:/Python/nanochat/data/parquet/token_cache.py:171)、[token_cache.py:196](D:/Python/nanochat/data/parquet/token_cache.py:196)；入口为 [base_train.py:969](D:/Python/nanochat/scripts/base_train.py:969) 附近的 `build_val_loader()`。

每次 BASE 验证新建 loader 和 `TokenCacheReader`，构造函数无条件调用 `verify_token_cache()`。该函数先验证源数据 manifest，再遍历全部 split 的 Token 与索引文件，不限于本次请求的 val split，也没有复用该进程已经验证的身份。

因此，即使每次只评很少的 val 数据，重复校验仍会读取完整 train/val/test 源及缓存；多 rank 会分别执行。这是与完整语料规模绑定的周期性开销。

WSL 最小 fixture 的 val 只有 1 个文档。连续构造两次 val reader，每次都 hash **16 个文件、19,153 字节**，包含全部 train/test 源 Parquet 和 Token/index 文件。

建议：复用已经验证的 reader 或受文件身份约束的校验结果，在文件身份变化时重新做完整字节校验；或明确拆分选定 split 的验证。不要直接删除完整性检查。

## 4. [P2，性能] 大行组的来源追踪退化为逐文档整组解码

位置：[dataloader.py:1079](D:/Python/nanochat/nanochat/dataloader.py:1079)，关键为第 1090、1096 行。

`provenance_by_ref()` 将整个行组的 `sample_id/source_id/domain` 转成 Python 行字典。若这些对象超过 16 MiB，则不保留当前组；下一份文档又重新 `read_row_group().to_pylist()`。

当跟踪消耗同一行组中的多份文档时，这会从一次解码退化成每文档一次整组解码。消耗整个行组时，可形成近似二次方的工作量。触发条件是 `--track-packed-refs` 或曝光审计开启、未使用 Token cache 且来源行组较大；项目默认 1024 行组通常不会超过这一阈值。

WSL CPU 复现：65,536 行，每行 64 位十六进制 sample ID、短 source/domain；解码元数据约 **30,512,440 字节**。取两个 B=1/T=8 批次，共 8 份文档：

| 配置 | 元数据整组读取次数 | 耗时 |
| --- | --- | --- |
| 不追踪 | 0 | 0.0557 秒 |
| 开启追踪 | 8 | 1.1066 秒 |

此场景约慢 **19.9 倍**。建议沿读取批次携带 provenance，或缓存紧凑的 Arrow 列块后按行转换；应保持有界内存，而不是在超限后逐文档重新解码全组。

## 5. [P2，坏输入] 分词器没有拒绝零有效训练语料

位置：[tok_train.py:363](D:/Python/nanochat/scripts/tok_train.py:363)，关联第 367–405 行。

训练结束后仅检查 quota shortfall（有 quota 时）及 round-trip，没有要求有效文档数和字符数大于 0。空语料得到的纯字节词表也能通过 round-trip，最终被标记为成功训练。

WSL 复现：默认 `vocab_size=13000`、零行 train Parquet、不启用 quota。RustBPE 处理 0 sequences、0 merges；脚本 exit 0，发布 tokenizer 与 `training_manifest`。其中 `sampled.documents=0`、`sampled.characters=0`，实际词表只有 **265** 个 ID。

建议：在发布前拒绝零有效采样。round-trip 只能检查编解码一致，不能证明训练实际消费了语料；不要把空数据准备误标为成功训练。

## 6. [P2，重复计算] 贪心推理仍做两次 top-k

位置：[engine.py:141](D:/Python/nanochat/nanochat/engine.py:141)，关联第 191、200 行。

`sample_next_token()` 在判断 `temperature == 0` 之前构造候选池。只要 `0 < top_k < vocab_size`，即使最终只需贪心最大值，也会执行两次 `torch.topk`、完整词表的排序分数构造和累加。此路径包括 `chat_eval` 的默认零温度、top_k=50 配置。

对于合法 logits，正数 top-k 不会改变贪心最大值及最低 Token ID 的平局选择。应保留非法 logits 检查，但不必为贪心模式构造候选池。

WSL CPU/CUDA 最小复现对每次贪心调用计数，均确认 **2 次 top-k**。同结果、同有限性检查的直接 argmax 对照，B=1、V=13056、top_k=50，预热后每轮 200 次、3 轮：

| 设备 | 当前采样中位耗时 | 直接贪心对照中位耗时 |
| --- | --- | --- |
| CPU，单线程 | 约 239 μs | 约 85 μs |
| RTX 4060 Ti | 约 493 μs | 约 169 μs |

CUDA 此场景每 Token 多约 0.32 ms，仅采样部分约 2.9 倍。不能据此声称整段模型推理提速 2.9 倍。建议先分流贪心路径，再为非零温度执行候选排序。

## 7. [P3，重复计算] EOS 准确率扫描无关位置的完整词表

位置：[loss_eval.py:253](D:/Python/nanochat/nanochat/loss_eval.py:253)。

SFT 验证先执行 `logits.argmax(dim=-1)`，随后才与 `stop_targets` 相与。除真实 EOS 目标位置外，所有 prompt 和正文位置的 argmax 结果都被丢弃。

WSL CPU 对照：B=2/T=512/V=13000，EOS 仅 2 处，8 次耗时中位数：

- 先对所有 1024 个位置求 argmax：**17.573 ms**。
- 先选择 `logits[stop_targets]` 再求 argmax：**0.054 ms**。

两种 EOS 统计结果一致。这只是该统计内核的约 325 倍差异，不是整段验证提速。建议仅计算 EOS 目标位置的预测；空 EOS 集合也应正确处理。

## 数值与其他观察

- 有效监督目标的全局归一化、FP16 整个累积窗口重试、GradScaler 同步、优化器更新前有限检查及 FP8 量化，本轮未找到证据充分的常规配置新溢出漏洞。不能据此保证长时间正式训练不会出现数值问题。
- BASE 的 warmup/warmdown 使用成功更新索引，最终一次实际更新不一定正好取到 `final_lr_frac`；短 smoke run 也可能始终处于 warmup。这属于日程约定或配置风险，本轮没有把它列成确定 BUG。
- `scripts/infer_bench.py:125–157` 仍在正式计时路径挂阶段观察器并逐步同步。已有设计文档要求区分吞吐与诊断测量，但尚未实施；本轮没有做关闭观察器的整请求配对测试，因此只记录测量口径风险，不计入以上 7 项。
- 多卡 SFT 的 `all_gather_object` 会把完整 packer/曝光状态复制到所有 rank；空 rank 也会执行全忽略批次的完整模型前后向。通信与零梯度仍必要，省掉本地计算不一定缩短最慢 rank 的关键路径；未做多卡性能测量，暂列后续优化观察。

## 验证边界与源码身份

本轮使用最小 fixture、真实 CPU SFT 入口和受控 CPU/CUDA 微基准，没有再次运行完整回归套件，也没有做长时间正式训练或多 GPU 端到端实验。上一轮完整测试通过，不覆盖本报告这些缺失的边界与性能场景。

关键文件在最终核对时仍包含上述路径。SHA256 简写：

| 文件 | SHA256 前 16 位 |
| --- | --- |
| nanochat/gpt.py | 289ac7ed3de392f5 |
| nanochat/engine.py | 2627732e8a9f83a8 |
| nanochat/dataloader.py | d2d2ecf2198b59ea |
| nanochat/token_cache_reader.py | 14d6b6c086f8f610 |
| nanochat/loss_eval.py | cac81bc478c2b1e0 |
| scripts/base_train.py | 7ce3cd872b7dea53 |
| scripts/chat_sft.py | fbd1e7048d6ab850 |
| scripts/tok_train.py | 52494861c5454f5c |
| data/parquet/token_cache.py | bbad69dbd481d812 |
