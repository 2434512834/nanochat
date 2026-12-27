# Nanochat 架构分段审计

状态 **BLOCKED**。工作树的生产入口仍有并行修改。五组模块级结果及发布缺口见 [架构消融报告](ARCHITECTURE_ABLATION_REPORT.md)。

## 基线及调用链

- `main` / `1b6b0b7f9afc092e59b9b4f7bb98b31a03645d91`，与本地 `github/main` 指针一致。工作树有大量原有实验产物及并行编辑。BASE、SFT、CLI、BPB 和多种稀疏注意力均在改动范围内。本文的行号指审计时工作树快照。
- `scripts/training_cli.py:115–186` → `scripts/base_train.py:799–830, 1249–1299, 2108–2115` → `nanochat/dataloader.py:738` 和 `GPT.forward` → `Block.forward` → `attention_class` / `AttentionBase.forward` → FA2 或 SDPA。BASE 默认 `native` / `gqa-2` / `L` / 2048 / `fa2_mode=full`。独立构造 `GPTConfig()` 为 6Q/6KV，训练入口才将默认 KV 头设为 2。GQA 在同层共享 KV 头，保留每个位置的 KV。
- `scripts/chat_sft.py:962–1049, 1229, 2261–2270` → `ConversationPacker` → shift/mask → checkpoint 对应 GPT。可见跨度继承模型窗口。当前工作树的 SFT 默认连续打包，`docs` 仍服务控制级别和部分评估逻辑。
- `Engine.generate_steps`（`nanochat/engine.py:468–634`）和 `ContinuousBatch.tick` / `_advance`（`nanochat/continuous_batch.py:244–306`）→ `GPT.forward(kv_cache=...)` → 同层后端和缓存。序列和请求独立，复用前缀仍有 token、模型版本和命名空间约束。

## 逐项判定

| 机制与位置 | 默认、影响及信息损失 | 处理与验证 |
|---|---|---|
| Independent Documents / Segment Mask，`gpt.py:975–1008`、`flash_attention.py:360–369` | BASE 提交版默认开，工作树默认连续。ID 连续区间内完整因果，禁止访问前一个区间；padding 作为末尾区间。 | 保留隔离及 BOS 标签保护。对照 C/D 与边界定向测试。 |
| Packed FA2，`fa2_train.py:38–51` | 文档隔离分支；偏移数组切为独立序列，跨文档完全不可见。 | 保留；CUDA SDPA 对照，外部 FA2 独立验收见消融报告。 |
| Segmented FA2，`fa2_train.py:54–93` | 选配。每个 query 块使用 `K/V[:end]`，底右因果对齐；merged-graph 用拼接的 LSE 和一次 full backward。分块本身无历史损失。 | 保留；不能将 packed varlen 的边界语义归给它。 |
| Chunked Attention，`attention/sharing.py:11–21`、`attention/__init__.py:36` | 选配 `chunked+nope` 的 chunk-local 层显式同块掩码，直接历史为块内前序位置；另一类层为 global NoPE。 | 保留实验。完整约束见 [注意力审计](ATTENTION_INFORMATION_LOSS_AUDIT.md)。 |
| Block attention，`attention/blocks.py:19–87, 127–328` | 选配。外层 query 小块是计算分块；各变体的选择、池化和局部掩码改变语义。 | 保留全部架构。 |
| Document / Conversation Position Reset，`gpt.py:998–1008` | 选配模型接口。当前工作树 BASE/SFT 训练 CLI 已不暴露该选项；位置平移本身不改变可见区域。 | 保留 RoPE 定义；见 [位置审计](ROPE_POSITION_AUDIT.md)。 |

## 生产兼容性

| 发现 | 默认与影响 | 修复与当前证据 |
|---|---|---|
| P1 旧隔离 BASE 断点，`scripts/base_train.py:614–622` | 并行修改后的入口拒绝旧隔离或位置重置 checkpoint 精确续训。提交版继承这两项，隔离曾是提交版新训练默认。 | 源码和 HEAD 差异确认。固定副本的真实入口用例复现拒绝且 checkpoint 哈希稳定。修复需恢复显式配置及旧状态策略继承，贯通 loader、后端、mask、BPB 和 resume，再测四步对 2+2。涉及并行编辑的策略仍待处理。 |
| P1 旧隔离 SFT 断点及入口，`scripts/training_cli.py:115–190,285–298`、`chat_sft.py:888`、`chat_sft_core.py:347–363` | 当前 BASE/SFT parser 未暴露历史隔离和 reset 参数。SFT 持久化配置强制为 0，`validate_resume_metadata` 明确拒绝隔离或重置断点。模型级隔离仍可执行。 | 源码及 HEAD 差异确认，模块级 C/D 和 FA2 已验证。恢复选项时需要联动 launcher 和旧策略续训验收。 |
| P2 续块历史无计量，`dataloader.py:1239,1322–1327` | 默认零重叠切分丢弃前一行的正文历史。旧指标描述续块、重放与裁剪，难以量化缺失范围。 | 已补上每块省略历史及受影响目标数，集成 BASE 日志及累计状态。详细验证见消融报告。 |

## 修改前计划

恢复历史可见性的策略涉及数据分布、标签预算和断点兼容。先验证 A–E，可定位的最小修复是报告 BASE 续块遗漏的历史正文。调用链为 row pack → `batch_metrics` → 成功更新的跨 rank 聚合 → checkpoint 累计指标 → 日志。新增两个整数统计，计算发生在 CPU，不改模型状态、训练游标或张量。观察风险包括将 overlap 当作重复监督、误计 BOS、热路径开销和恢复时历史累计口径。验收覆盖 0/非零重叠、隔离开关、fair packing、数据重放、KV/RoPE/SFT 定向套件，并使用真实入口验证能执行的断点路径。

历史风险逐类映射见 [架构消融报告](ARCHITECTURE_ABLATION_REPORT.md)。历史资料参照 `docs/审计/CALL_CHAIN_AUDIT.md`、`MODEL_BYPASS_AUDIT.md`、`NON_LLM_CODE_INVENTORY.md` 和 `docs/llm_training_audit/16_LONG_CONTEXT.md`。当前代码和实跑优先。
