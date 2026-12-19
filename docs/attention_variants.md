# 注意力选项与厂商参考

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
- 现有 KVCache 仍按所有层和头预分配。CSA2 用稠密掩码计算，递归层使用 PyTorch 扫描。显存占用、吞吐量和长上下文表现需单独实测。
- 入口为 scripts/base_train.py。独立的 GPU 预检搜索工具尚未覆盖这些实验架构。
