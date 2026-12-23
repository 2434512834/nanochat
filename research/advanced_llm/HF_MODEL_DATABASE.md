# Hugging Face 模型、配方与数据快照

**选择依据**　先用 Dense、GQA 和短训练检验基础设施，再独立测稀疏召回与缓存。不要按参数量或模型卡上不同协议的分数选架构。此次只读公开文本、JSON、源文件和权重索引，未下载权重、执行远程代码、启动 GPU 或跑公开评测。

核验日 2026-12-23 UTC。[结构化记录](sources/huggingface.json) 含 15 项模型或转换发布物、4 份数据卡。日期采用 HF 本次核对版本的 lastModified，另外保留建库日期，均不能替代宣布首发的日期。按 revision 读取文件并对响应内容计算 SHA-256。SHA 是本次读到的文件内容指纹，未代表完整分片。受限资源保留 HTTP 状态，无权重访问或再分发授权推断。

## 模型证据

卡、配置、分词和生成分别链接到同一版本。位置来自 max_position_embeddings 或 model_max_length，生成列仅摘最终停止 ID。缺文件不推断默认值。分类、收益、局限、建议和实际核验层次见下一表。

| 组织与模型卡 | 快照与许可标记 | 配置与位置 | 分词器类 | 生成 EOS |
|---|---|---|---|---|
| [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/README.md) | 2026-12-08 · apache-2.0 | [qwen4_moe · 1048576](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json) | [Qwen4Tokenizer](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/tokenizer_config.json) | [248046,248044](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/generation_config.json) |
| [deepseek-ai/DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/README.md) | 2026-10-16 · mit | [deepseek_v41 · 1048576](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json) | [PreTrainedTokenizerFast](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/tokenizer_config.json) | 未列 |
| [deepseek-ai/DeepSeek-V3.2](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/a7e62ac04ecb2c0a54d736dc46601c5606cf10a6/README.md) | 2025-12-01 · mit | [deepseek_v32 · 163840](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/a7e62ac04ecb2c0a54d736dc46601c5606cf10a6/config.json) | [LlamaTokenizerFast](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/a7e62ac04ecb2c0a54d736dc46601c5606cf10a6/tokenizer_config.json) | [1](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/a7e62ac04ecb2c0a54d736dc46601c5606cf10a6/generation_config.json) |
| [moonshotai/Kimi-K2-Instruct](https://huggingface.co/moonshotai/Kimi-K2-Instruct/blob/fd1984e2b7a3350dbf7305fe73a4ede25c14de50/README.md) | 2026-04-23 · Modified MIT | [kimi_k2 · 131072](https://huggingface.co/moonshotai/Kimi-K2-Instruct/blob/fd1984e2b7a3350dbf7305fe73a4ede25c14de50/config.json) | [TikTokenTokenizer](https://huggingface.co/moonshotai/Kimi-K2-Instruct/blob/fd1984e2b7a3350dbf7305fe73a4ede25c14de50/tokenizer_config.json) | [163586](https://huggingface.co/moonshotai/Kimi-K2-Instruct/blob/fd1984e2b7a3350dbf7305fe73a4ede25c14de50/generation_config.json) |
| [zai-org/GLM-4.5](https://huggingface.co/zai-org/GLM-4.5/blob/cbb2c7cfb52fa128a9660cb1a7a78e017899e115/README.md) | 2025-08-11 · mit | [glm4_moe · 131072](https://huggingface.co/zai-org/GLM-4.5/blob/cbb2c7cfb52fa128a9660cb1a7a78e017899e115/config.json) | [PreTrainedTokenizer](https://huggingface.co/zai-org/GLM-4.5/blob/cbb2c7cfb52fa128a9660cb1a7a78e017899e115/tokenizer_config.json) | [151329,151336,151338](https://huggingface.co/zai-org/GLM-4.5/blob/cbb2c7cfb52fa128a9660cb1a7a78e017899e115/generation_config.json) |
| [meta-llama/Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) | 2024-09-25 · llama3.1 | 401 | 401 | 401 |
| [google/gemma-3-4b-it](https://huggingface.co/google/gemma-3-4b-it) | 2025-03-21 · gemma | 401 | 401 | 401 |
| [mistralai/Mixtral-8x7B-Instruct-v0.1](https://huggingface.co/mistralai/Mixtral-8x7B-Instruct-v0.1/blob/602298b38fe326f77cfaa480a57cd0494aaf3bfb/README.md) | 2026-11-24 · apache-2.0 | [mixtral · 32768](https://huggingface.co/mistralai/Mixtral-8x7B-Instruct-v0.1/blob/602298b38fe326f77cfaa480a57cd0494aaf3bfb/config.json) | [LlamaTokenizer](https://huggingface.co/mistralai/Mixtral-8x7B-Instruct-v0.1/blob/602298b38fe326f77cfaa480a57cd0494aaf3bfb/tokenizer_config.json) | [2](https://huggingface.co/mistralai/Mixtral-8x7B-Instruct-v0.1/blob/602298b38fe326f77cfaa480a57cd0494aaf3bfb/generation_config.json) |
| [moonshotai/Kimi-Linear-48B-A3B-Instruct](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct/blob/e1df551a447157d4658b573f9a695d57658590e9/README.md) | 2025-12-16 · mit | [kimi_linear · 1048576](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct/blob/e1df551a447157d4658b573f9a695d57658590e9/config.json) | [TikTokenTokenizer](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct/blob/e1df551a447157d4658b573f9a695d57658590e9/tokenizer_config.json) | [163586](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct/blob/e1df551a447157d4658b573f9a695d57658590e9/generation_config.json) |
| [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/812d96e10a0dd82b69d749e68693698cf6c36daa/README.md) | 2026-11-07 · Qwen Community 1.0 | [qwen4_exp · 262144](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/812d96e10a0dd82b69d749e68693698cf6c36daa/config.json) | [Qwen2Tokenizer](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/812d96e10a0dd82b69d749e68693698cf6c36daa/tokenizer_config.json) | [248046,248044](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/812d96e10a0dd82b69d749e68693698cf6c36daa/generation_config.json) |
| [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/README.md) | 2025-07-26 · apache-2.0 | [qwen3 · 40960](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/config.json) | [Qwen2Tokenizer](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/tokenizer_config.json) | [151645,151643](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/generation_config.json) |
| [deepseek-ai/DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/e815299b0bcbac849fa540c768ef21845365c9eb/README.md) | 2025-03-27 · LICENSE-CODE / LICENSE-MODEL | [deepseek_v3 · 163840](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/e815299b0bcbac849fa540c768ef21845365c9eb/config.json) | [LlamaTokenizerFast](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/e815299b0bcbac849fa540c768ef21845365c9eb/tokenizer_config.json) | 未列 |
| [moonshotai/Kimi-K2.5](https://huggingface.co/moonshotai/Kimi-K2.5/blob/94b44e57fb4797fde1c1872bed70aef3c93a07f6/README.md) | 2026-11-20 · Modified MIT | [kimi_k25 · 262144](https://huggingface.co/moonshotai/Kimi-K2.5/blob/94b44e57fb4797fde1c1872bed70aef3c93a07f6/config.json) | [TikTokenTokenizer](https://huggingface.co/moonshotai/Kimi-K2.5/blob/94b44e57fb4797fde1c1872bed70aef3c93a07f6/tokenizer_config.json) | [163586](https://huggingface.co/moonshotai/Kimi-K2.5/blob/94b44e57fb4797fde1c1872bed70aef3c93a07f6/generation_config.json) |
| [ggml-org/Qwen4-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/blob/3491e7cd686ae33d406931faf76db98fc6cb9c06/README.md) | 2026-12-13 · apache-2.0 | 未列 | 未列 | 未列 |
| [moonshotai/Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/c51ef0766d2cef8b78c972f97710245f9866c939/README.md) | 2026-12-17 · Kimi K3.1-Pro | [kimi_k31 · 1048576](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/c51ef0766d2cef8b78c972f97710245f9866c939/config.json) | [TikTokenTokenizer](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/c51ef0766d2cef8b78c972f97710245f9866c939/tokenizer_config.json) | [163586](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/c51ef0766d2cef8b78c972f97710245f9866c939/generation_config.json) |

## 版本之间可迁移的内容

| 对象与类别 | 原理与取舍 | 本地差距与建议 | 来源和核验层次 |
|---|---|---|---|
| Qwen4-35B-A3B · 混合注意力 | 40 层 GDN 与 QSA 按 3∶1 交错，35B 语言主干。稀疏检索与定长状态互补，主 KV 仍随长度增加 | 本地缩比图有训练代理梯度。分开验收索引梯度与推理候选 | [卡、配置与实现静读](https://github.com/huggingface/transformers/blob/c23aa74ff04364e6fcf88e97c5a4a256f0bbeb70/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1542) |
| DeepSeek-V4.1-Flash · 压缩检索 | 20 层因果编码器和 20 层解码器，128 窗口，CSA2 取 512 项。跨层共享减少冗余，回滚复杂 | 本地 CSA2 层表不同。先对照完整缓存 | [卡、配置与实现静读](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L740) |
| DeepSeek-V3.2 · 稀疏检索 | 61 层，MLA 秩 512，64 个索引头选 2048 位置。可减少候选，掩码实现仍算全分数 | 本地可选共享索引。分别量候选召回和实际访存 | [卡、配置与实现静读](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/a7e62ac04ecb2c0a54d736dc46601c5606cf10a6/inference/model.py#L435) |
| Kimi-K2-Instruct · MLA 与 MoE | 61 层，首层 Dense，384 路由专家取 8 加 1 共享。按需激活，专家存储较大 | 工具与词表约定不同。核对路由与模板，不按类名认定 DeepSeek 权重 | [卡、配置与实现静读](https://huggingface.co/moonshotai/Kimi-K2-Instruct/blob/fd1984e2b7a3350dbf7305fe73a4ede25c14de50/modeling_deepseek.py#L393) |
| GLM-4.5 · GQA 与 MoE | 92 层，96 Q / 8 KV，部分旋转 0.5，160 专家取 8 加 1 共享。减少 KV，组路由增加复杂度 | 本地路由分组策略不同。单测选择偏置与实际聚合权重 | [卡、配置与实现静读](https://github.com/huggingface/transformers/blob/c23aa74ff04364e6fcf88e97c5a4a256f0bbeb70/src/transformers/models/glm4_moe/modeling_glm4_moe.py#L174) |
| Llama-3.1-8B-Instruct · Dense 与 GQA | Llama 3.1，分组查询与多轮指令模板。便于稠密对照，权重受访问约束 | 未取得原始配置。先核模板边界和公开实现 | [公开元数据、论文与库源码。原始文件 401](https://github.com/huggingface/transformers/blob/c23aa74ff04364e6fcf88e97c5a4a256f0bbeb70/src/transformers/models/llama/modeling_llama.py#L206) |
| gemma-3-4b-it · 局部与全局 | Gemma 3 4B，报告的 5∶1 局部与全局层，局部窗 1024。降低 KV 压力，局部层缺直接远距访问 | 128K 涉及后期扩窗。与从初始化指定长度的实验分列 | [公开元数据、论文与库源码。原始文件 401](https://github.com/huggingface/transformers/blob/c23aa74ff04364e6fcf88e97c5a4a256f0bbeb70/src/transformers/models/gemma3/modeling_gemma3.py#L280) |
| Mixtral-8x7B-Instruct-v0.1 · MoE | 32 层，32 Q / 8 KV，8 专家选 2，sliding_window 为空。路由简单，不能假定始终使用局部窗口 | 本地专家宽度不同。同激活预算对照共享专家 | [卡、配置与实现静读](https://github.com/huggingface/transformers/blob/c23aa74ff04364e6fcf88e97c5a4a256f0bbeb70/src/transformers/models/mixtral/modeling_mixtral.py#L108) |
| Kimi-Linear-48B-A3B-Instruct · 线性混合 | 20 KDA 加 7 MLA，最后一层为 MLA，model_max_length 为 1048576。通道级遗忘灵活，新增递推状态 | 本地 KDA 是 GDN 派生实现。核对 chunk 与 recurrent 状态 | [卡、配置与实现静读](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct/blob/e1df551a447157d4658b573f9a695d57658590e9/modeling_kimi.py#L444) |
| Qwen3.8-Flash-Next · 混合前代 | qwen4_exp，48 层，512 选 10。有研究消融，配置与 Qwen4 正式版不同 | 本地不能将两个版本互换。独立做学习率和层表对照 | [卡、配置与论文](https://arxiv.org/abs/2608.30320) |
| Qwen3-0.6B · Dense 对照 | 28 层，16 Q / 8 KV。卡写 32768，配置 40960。小规模可研究，长度口径不同 | 中文词表与本地不同。报告按字节计分和位置边界 | [卡、配置与实现静读](https://github.com/huggingface/transformers/blob/c23aa74ff04364e6fcf88e97c5a4a256f0bbeb70/src/transformers/models/qwen3/modeling_qwen3.py#L203) |
| DeepSeek-V3 · MLA | 61 层，秩 512，首 3 层 Dense。压缩缓存，需额外低秩投影 | 本地自定义秩。以展开和吸收两种形式核对 | [卡、配置与实现静读](https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/model.py#L396) |
| Kimi-K2.5 · 多模态文字路径 | K2.5 文本配置 61 层，384 取 8，位置 262144。可对照多模态接入，模板不可直接套用 | 仅评文字输入。分开记录 K2 和 K2.5 的版本 | [卡、配置与包装层局部](https://huggingface.co/moonshotai/Kimi-K2.5/blob/94b44e57fb4797fde1c1872bed70aef3c93a07f6/modeling_kimi_k25.py#L176) |
| Qwen4-35B-A3B-GGUF · GGUF 量化 | ggml-org 转换，含分张量量化及 PLE 表说明。减小驻留，具有量化误差 | 本地 Strata 与该文件版不同。记录具体文件 SHA 与精度，禁止代替 BF16 同权重验收 | [转换卡和文件清单](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/blob/3491e7cd686ae33d406931faf76db98fc6cb9c06/README.md) |
| Kimi-K3.1-Pro · KDA 与 Gated DSA | 93 层，69 KDA 加 24 门控 DSA，索引 32 头取 2048，末两层均为 DSA。保留末端检索，存在路由与索引成本 | 本地 kimi-pro 只有相近调度。先对齐层表、索引维度、门控下界 | [卡与配置类，未核前向](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/c51ef0766d2cef8b78c972f97710245f9866c939/configuration_kimi_k3.py#L6) |

### 五处会改变实验结论的差异

- Qwen4 的 tokenizer 另有 [编码协议](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/README-tokenizer.md)。即使部分停止 ID 与 3.8 相同，也应对 tokenizer、特殊标记、聊天模板与推理预算分别做版本绑定。Qwen3-0.6B 的模型卡长度与配置上限不同。具体解释见 [Qwen4 证据链](QWEN_RESEARCH.md)。
- DeepSeek-V3 与 V4.1-Flash 在所查文件列表未见独立 generation_config.json。V3.2 存在此文件。应固定调用端参数和协议，避免把缺失字段误读为关闭采样。[DeepSeek 版本分析](DEEPSEEK_RESEARCH.md) 将参考代码的掩码与真实稀疏访存分开。
- Kimi Linear 配置的最后一层属于 MLA。Kimi-K3.1-Pro 的 dsa_layers 包括 92、93，卡片称 69 个 KDA 和 24 个 Gated DSA，实际与索引列表吻合。该版仅验证卡片、配置与配置类，本轮未核对其完整执行后端。[本地派发](../../nanochat/attention/__init__.py) 的 kimi-pro 分支也会强制末层切换，不据此认定数值等价。
- Meta 和 Google 的 HF 原始文件返回 401，未尝试规避。另读了 [Llama 3.1 提示模板](https://www.llama.com/docs/model-cards-and-prompt-formats/llama3_1/)、[Llama 3 报告](https://arxiv.org/html/2407.21783v2)、[Google 模型卡](https://ai.google.dev/gemma/docs/core/model_card_3) 及 [Gemma 3 报告](https://arxiv.org/html/2503.19786v1)。Gemma 3 报告明确说明 4B 等先以 32K 预训练，后期扩展到 128K。不能将其归为本项目从初始化指定 128K 的训练证据。
- [Safetensors](https://huggingface.co/docs/safetensors/en/index) 描述张量存储。[GGUF](https://huggingface.co/docs/hub/en/gguf) 支持部署元数据和多种量化。上表 Qwen4 转换来自 ggml-org。同一包内表、主权重、门控可能使用不同表示。若做对照，独立记录文件哈希、实现版本、量化类型、模板和答案差异。格式本身不能证明原始参数一致、能继续训练或依赖代码可信。

## 可读训练配方的边界

以下两条 ms-swift 记录固定在 [v4.6.2 对应提交](https://github.com/modelscope/ms-swift/commit/4e79e7c131db1a17cd56b1bfc931c9b52e29f635)，提交日期为 2026-12-07 UTC。版本日期与模型首发、内部训练日期分开。

| 版本与分类 | 来源、原理与限制 | 本地建议和核验 |
|---|---|---|
| Qwen4 文本 LoRA，ms-swift v4.6.2 | [FSDP2](https://github.com/modelscope/ms-swift/blob/v4.6.2/examples/models/qwen4_moe/fsdp2_sft.sh) 与 [Megatron](https://github.com/modelscope/ms-swift/blob/v4.6.2/examples/models/qwen4_moe/megatron_sft.sh) 选择 35B-A3B，LoRA 秩 8，Megatron 例设专家并行 8。PLE 卸载冻结会改变可训练集合。 | 静读脚本。先核对 requires_grad、优化器组和首步更新，仅作为后训练参考。 |
| V4.1，ms-swift v4.6.2 | [多机 SFT](https://github.com/modelscope/ms-swift/blob/v4.6.2/examples/models/deepseek_v41/megatron_sft.sh) 默认模型为 Flash，脚本按 TP 1 及多机组合设计。 | 仅核启动参数，不能代表单卡可行或完整原始预训练。 |
| OLMo 2，2025-11-24 仓库快照 | [阶段一 YAML](https://github.com/allenai/OLMo/blob/090253dac6688f2532509daa7aa2eb5fae50e956/configs/official-1124/OLMo2-7B-stage1.yaml) 给出余弦预热与阶段预算，可更直接比较预训练调度。 | 静读配置。用本地实际目标 token 计数换算，另检末步与恢复。 |

## 数据和评测隔离

| 组织与分类 | 日期与许可标记 | 原理与取舍 | 本地差距及使用条件 | 核验 |
|---|---|---|---|---|
| [allenai/dolma](https://huggingface.co/datasets/allenai/dolma/blob/7f48140530a023e9ea4c5cfb141160922727d4d3/README.md) · 预训练 | 2024-04-17 · odc-by | 多来源混合语料。覆盖广，单源许可与中文比例需核 | 本地缺相同处理顺序。先借鉴来源账本 | 数据卡与元数据，未加载样本 |
| [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k/blob/740312add88f781978c0658806c59bc2815b9866/README.md) · 数学评测 | 2026-03-23 · mit | 题目与答案独立计分。终值可验，可能被训练污染 | 本地需冻结提示和抽取规则。仅用隔离 test 做盲评 | 数据卡与元数据，未加载样本 |
| [zai-org/LongBench](https://huggingface.co/datasets/zai-org/LongBench/blob/5e628be450b7e67fb7ae6e201bd6d8f7056f7672/README.md) · 长文评测 | 2024-12-18 · 元数据未注明 | 双语多任务测试。可测跨段信息，历史加载脚本有兼容风险 | 不能用 5K 至 15K 的典型任务证明百万长度。先审许可和拆分，再隔离中文及多文档子集 | 数据卡与元数据，未加载样本 |
| [HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/blob/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/README.md) · 网页预训练 | 2025-07-11 · odc-by | 教育质量分类筛选网页。可减少低质量内容，教师偏差可能转移 | 英语阈值不适于中文。先做中文分桶人工标注与审计 | 数据卡与元数据，未加载样本 |

仅使用许可与用途已明确的样本。以来源、版本、子集、split、规范化前后内容指纹和拆分规则联合标识数据。先冻结测试集，再对 BASE、SFT、蒸馏样本及教师检索库做精确和近重复排查。分开保存无效样本、拒绝理由、提示模板、输出、参考答案和可复核的失败样例。此处没有新增训练数据或复用测试题。
