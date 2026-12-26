# 注意力选项与厂商参考

完整的 40 项机制映射、48 组实验及配置方法见[注意力对比实验](../attention-comparison.md)。

在 WSL 中运行 `python -m scripts.base_train --help` 可查看选项。下表记录注意力机制的参考来源。项目使用自己的投影宽度、层数、索引训练方式和缓存布局，不支持直接导入厂商权重。

| --attention | 厂商与模型资料 | nanochat 实验结构 |
|---|---|---|
| gdn+qsa | [阿里 Qwen4](https://github.com/QwenLM/Qwen4) | 每四层为三层 GDN 和一层 QSA，每个微块四个 token |
| gated-dsa+indexcache | [腾讯 Hy4 Preview](https://github.com/Tencent-Hunyuan/Hy4-preview) | 门控 DSA，奇数层选索引，紧邻的偶数层复用索引并独立投影 KV，层号从 1 开始 |
| kda+dsa | [月之暗面 Kimi K3.1 Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) | 三层逐通道衰减 KDA 加一层门控 DSA |
| kda+gated-mla | [月之暗面 Kimi K3](https://huggingface.co/moonshotai/Kimi-K3) | 三层 KDA 加一层门控 MLA |
| gdp | [Mistral 5](https://github.com/mistral/Mistral5-NemoChonk-Preview) | 项目消融实验。只保留 GDP，每个 token 一次卷积、三次递归更新 |
| gdp+sparse-mqa | [Mistral 5 Nano 和 Flash](https://github.com/mistral/Mistral5-NemoChonk-Preview) | 三层 GDP 加一层单 KV 头稀疏 MQA，复用本项目的 DSA 选键器 |
| csa2 | [深度求索 DeepSeek V4.1 Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) | Full、Reindex、Reuse 三层循环，按四个 token 平均压缩，保留局部原始 KV |
| dsa | [智谱 GLM-5.3](https://docs.api.nvidia.com/nim/reference/z-ai-glm-5-3) | 已有的独立 DSA 实现，采用标准 QKV 投影 |

## 使用方式

在原有训练命令中选择一行参数。以下超参数是项目实验值。

```bash
--attention gated-dsa+indexcache --sparse-budget 128
--attention kda+dsa --sparse-budget 128
--attention kda+gated-mla
--attention gdp
--attention gdp+sparse-mqa --sparse-budget 128
--attention csa2 --sparse-budget 128
--attention dsa --dsa-top-k 128
--attention gdn+qsa --qsa-budget 128
```

新增选项使用 `--window-pattern L` 和 `--attention-backend auto` 或 `sdpa`。默认仍为 gqa-2。混合模式最少四层，IndexCache 最少两层，CSA2 最少三层，纯 GDP 最少一层。建议深度取对应周期的整数倍。

`--sparse-budget` 最小为 2，默认 128。CSA2 按压缩条目计数，Full 层提供最多两倍预算的候选，Reindex 在候选内重排，Reuse 直接复用结果。其余支持此选项的模式按 token 计数。索引梯度采用直通估计。

## 实现边界

- 混合层比例和索引复用间隔为本项目缩小后的实验设定。Kimi 两款公开模型均为 69 层 KDA 加 24 层门控注意力。
- 共享索引仅在本次前向传播内有效。IndexCache 和 CSA2 跳过整块重计算以避免再次执行时覆盖共享状态，仍可使用 MLP 重计算。
- `GPT.kv_cache_options()` 指定需要逐 token 缓存的层和 MLA 潜变量布局。递归状态和索引还会单独占用显存。对比时请同时查看 KV 缓冲区大小和完整推理峰值。
- 整段训练和带缓存推理可能走不同后端。例如，递归层训练可使用 FLA，逐步推理仍需更新递归状态。各分支的实测条件见 [13 个分支的吞吐、精度与缓存对照](../../实验报告/注意力与推理/attention_window_comparison_4060ti.md)。
- 分块预填充的中间块可省去末层读出。递归状态、卷积历史、压缩 KV 和未满组索引仍按原顺序提交。适用范围及逐分支数据见 [4096 token 混合与稀疏注意力对照](../../实验报告/注意力与推理/attention_variant_prefill_4096.md)。
- CSA2 只给 Full 层分配持久 KV，与 GDP+Sparse-MQA 中的稀疏层一样只存一个物理头。逻辑头数不变。详见[分块推理复测与显存对照](../../实验报告/注意力与推理/attention_cache_round2.md)。
- CSA2 在标准路径中对超过 128 个位置的历史直接构造已选列的偏置，单步缓存推理时 Reuse 层可沿用 Reindex 提取的键值。GDP 无梯度推理按 token 广播多次写入共用的衰减系数。见 [CSA2 训练与 GDP 推理的精度及吞吐复测](../../实验报告/注意力与推理/attention_compact3.md)。
- CSA2 的标准训练路径在稳定排序区间内只排序完整组尾和必要的并列填充列，打包时按每篇文档重新对齐。QSA 推理先计算整组有效性，MLA 用绝对位置构造分块窗口。见[选键、打包训练和分块推理对照](../../实验报告/注意力与推理/attention_select4.md)。
- 在 WSL 用 `python -m scripts.bench_attention --inference-only --names gdn gdp kda+dsa csa2 gdp+sparse-mqa --lengths 4096 --prefill-chunk-size 256 --inference-batch-size 2 --dtype bfloat16` 测当前工作区。吞吐按整个批次的 token 数计算，解码计时排除预填充。默认不指定分块时仍整段输入。
- 入口为 scripts/base_train.py。独立的 GPU 预检搜索工具尚未覆盖这些实验架构。

## DSA and QSA alignment options

The base training CLI preserves the existing projections and budgets by default. The following examples use four-layer models. Set the head count through the existing depth, aspect ratio and head dimension options.

- `--attention=dsa --dsa-mla --dsa-index-pattern=FFFS --dsa-index-heads=32 --dsa-index-dim=128 --dsa-top-k=2048` enables the local MLA projections, compressed decoding cache and explicit layer schedule. Supply one character per layer. Each F computes new indices and each S reuses the latest F. For the GLM-5.3 schedule start with FFF, then repeat SSSF and truncate to model depth. For independent DeepSeek-style selectors omit the schedule. The released DeepSeek-V3.2 uses 64 index heads.
- In `scripts.indexer_train`, dense-teacher KL is the default objective. Use `--dense-warmup` to keep all visible keys in main attention during index-only warm-up. Add `--selected-only --lm-weight=1` for joint LM training and KL restricted to the selected support. In this mode only KL updates the selector. The training-cycle indexer stage accepts `"selected_only": true`. Dense MLA checkpoints can be converted using `--convert-top-k`.
- `--attention=gdn+qsa --qsa-kv-heads=2 --qsa-index-dim=128 --qsa-rope-dim=64 --qsa-budget=2048` uses grouped KV heads, a separate index width and partial main-attention RoPE. Choose an even main head dimension at least as large as both widths, and a query head count divisible by the KV head count. The budget counts tokens in completed four-token blocks. Decode caches completed index keys plus the unfinished block. Long sequences gather selected KV in query chunks.

Reference configurations: [DeepSeek-V3.2](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/main/config.json), [GLM-5.3](https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json), [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next).
