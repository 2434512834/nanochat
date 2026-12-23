# Qwen4 文字主干与训练证据

**结论**　将 Qwen4-35B-A3B 作为混合注意力研究样本。最有价值的本地对照是检查索引器实际收到哪些梯度，以及长距离证据在选块时损失了多少。保留 Dense 模型和已有 tokenizer。上游同权重数值等价、原生百万长度训练与有效检索能力均未验证。

## 先分清发布对象

| 对象与时间 | 直接证据 | 可成立的结论 | 不能据此认定 |
|---|---|---|---|
| Qwen Team，2026-12-04 | [发布仓库](https://github.com/QwenLM/Qwen4/blob/a2d8b7b6ebc9500b13725877f2cefacae5e72e25/README.md#L50)、[模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/README.md)、[配置](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json) | 发布的是带视觉编码器的后训练权重。语言主干约 35B，每 token 激活约 3B，另列约 20B n-gram 和 2B MTP。12 月 7 日官方记录更新了 MTP。 | 3B 即总驻留量、公开模型等同 Max、整套预训练配方可复现。 |
| Qwen Team，2026-08-31 | [On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability](https://arxiv.org/abs/2608.30320)、[报告正文](https://arxiv.org/html/2608.30320v1) | 35B 卡片引用这份前代报告。其研究包括继续预训练时把部分全注意力换为 QSA，组合 GDN、四支路残差和 Muon 并做消融。 | Qwen4 每阶段层表、优化器分工、学习率、批量预热、QSA 损失系数与报告相同。 |
| Yadav 等，2026-12 | [Qwen4-35B-A3B on One H100](https://arxiv.org/abs/2612.17856) | 第三方部署研究，可参考测量分项。 | 团队训练论文、本机性能或单卡训练可行性。 |

检索官方仓、HF 引文、arXiv 的 Qwen4 名称和 QSA 关键词后，本轮未核到公开 35B 版本独立的官方完整训练论文。具体语料、采样顺序、从初始化起的长度分布、训练时 KV 精度、索引器训练目标、MTP 各步权重和 Max 内部细节仍未知。仓库同一页的 [Qwen3.8-Flash-Next 段落](https://github.com/QwenLM/Qwen4/blob/a2d8b7b6ebc9500b13725877f2cefacae5e72e25/README.md#L29-L46) 明确讨论前代。它的 [配置](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/812d96e10a0dd82b69d749e68693698cf6c36daa/config.json) 为 qwen4_exp、48 层、262144 位置，不能用模型类型前缀给它改名。

## 从配置追到计算图

核验日 2026-12-23 UTC。[HF 快照](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json) 固定在 `c93e56b88723044caa5fb44d752795e41f7a0cc8`，配置写 Transformers 5.26.0.dev0。本轮静读的 [Transformers 源码](https://github.com/huggingface/transformers/blob/c23aa74ff04364e6fcf88e97c5a4a256f0bbeb70/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py) 在 `c23aa74ff04364e6fcf88e97c5a4a256f0bbeb70`，与 [历史数值门禁](../../docs/qwen4_official_numerical_parity.md) 的参考版本不同。升级前须先比较源码和重新绑定环境指纹。

| 组件 | 配置与源码核对 | 收益、代价与本地处置 |
|---|---|---|
| 层分布 | 宽 2048，共 40 层，每 4 层末尾的 full_attention 进入 [DecoderLayer](https://github.com/huggingface/transformers/blob/c23aa74ff04364e6fcf88e97c5a4a256f0bbeb70/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1542-L1594) 的分支，调用带 QSA 索引器的 Attention。其余 30 层为线性递推。 | 名称 full_attention 不能证明每步稠密读取。缩小时先统计实际层表，本地 [分派](../../nanochat/attention/__init__.py) 按层号取模，少于四层可能完全没有 QSA。 |
| GDN | [主路径](https://github.com/huggingface/transformers/blob/c23aa74ff04364e6fcf88e97c5a4a256f0bbeb70/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L456-L641) 对 QKV 做宽度 4 的因果深度卷积。16 组 QK 对应 32 组 V，每头 128。写门为 sigmoid，衰减对数由负指数尺度乘 softplus 产生。已有状态的单 token 走递推，有分块实现及内核入口。 | 状态不随总长度线性增长，精确回忆受压缩限制。核对 [本地 GDN](../../nanochat/attention/gdn.py) 的 FP32 状态、卷积历史、归一化及输出门舍入。显式记录 FLA 与原生路径。 |
| QSA 索引 | [索引器](https://github.com/huggingface/transformers/blob/c23aa74ff04364e6fcf88e97c5a4a256f0bbeb70/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1316-L1379) 使用 4 个查询头、1 个共享键头，维度 128。每 4 个完整 token 的键做 FP32 均值，再归一化并取组首位置旋转。按头对点积做 ReLU 后求和并缩放。[选择器](https://github.com/huggingface/transformers/blob/c23aa74ff04364e6fcf88e97c5a4a256f0bbeb70/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1099-L1202) 用 2048 token 预算选至多 512 组，另纳入未完成尾组的 0–3 个合法位置。 | 最多 2051 个位置，尾组和文档边界要单测。索引是 MQA 形状，主注意力为 GQA。硬 Top-K 的整数索引不会把主损失对选择的梯度传给打分器。 |
| 主注意力 | [Attention](https://github.com/huggingface/transformers/blob/c23aa74ff04364e6fcf88e97c5a4a256f0bbeb70/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1419-L1508) 使用 16 个 Q 和 2 个 KV 头，头宽 256，先缩放归一化，再旋转 64 维，基数 10⁷。缓存原始逐 token 的主 K/V，索引器另缓存压缩键与尾部。在选定位置进行注意力并用 sigmoid 门控。 | 筛选可降低主计算，仍需存原始键值。分数遍历历史组，朴素全序列索引开销仍随长度平方增长。源码还可由索引构造掩码，须观测实际后端和真实访存。 |
| MoE | [路由器](https://github.com/huggingface/transformers/blob/c23aa74ff04364e6fcf88e97c5a4a256f0bbeb70/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L700-L743) 将路由 logits 以 FP32 softmax 归一化，256 个专家取 8 个，另加 1 个经门控的共享专家。中间宽度 512。 | 每 token 只调用部分专家，显存和通信依赖总专家数。配置中的辅助损失系数不能证明上游训练如何启用它。本地 [build_ffn](../../nanochat/training_routes/experts.py) 在零专家时仍为 Dense。 |
| 残差与表 | [门控](https://github.com/huggingface/transformers/blob/c23aa74ff04364e6fcf88e97c5a4a256f0bbeb70/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L1511-L1594) 的四支路读写使用低秩 256。第 2 层配 [PLE](https://github.com/huggingface/transformers/blob/c23aa74ff04364e6fcf88e97c5a4a256f0bbeb70/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L789-L988)，二、三元组基表规模一千万。 | 局部模式可增加容量，表加载、跨文档边界和预取代价须计入。本地 [Block](../../nanochat/gpt.py) 仍需另设 qwen_gated_streams 和 ngram_buckets。 |
| 词表与生成 | [tokenizer 配置](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/tokenizer_config.json)、[协议代码](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/encoding_qwen4.py#L120)、[生成配置](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/generation_config.json) 分开发布。填充后词表 248320。文本配置 EOS 248044，生成停止集合包含 248046 与 248044，采样温度 1、top-p 0.95、top-k 20。 | 生成文件与模型卡非思考模式建议不同。教师需固定协议和采样，学生按本地 tokenizer 重新编码，不混用 EOS、PAD、监督掩码。 |

### 缓存量的可复算下界

假设批量 1、无分页浪费，十个 QSA 层完整保留 BF16 K/V。每 token 为 `10 × 2 × 2 × 256 × 2 = 20480` 字节，1048576 个位置即 **20 GiB**。每四个位置额外一个 128 维 BF16 索引键，十层共 **640 MiB**。三十层 GDN 的 FP32 矩阵约 `30 × 32 × 128 × 128 × 4 = 60 MiB`。这是指定表示下的理论量，不含卷积、掩码、权重、激活、草稿模块、分配器和并发请求。量化、分片、卸载须重新核算。[权重索引](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/model.safetensors.index.json) 实读 1466 个键、33 片、元数据声明 113646523896 字节。仅核对索引，无本轮分片完整性证明。

### 研发顺序和否决条件

1. 从 [架构参数](../../nanochat/training_routes/architecture.py) 的 text_profile 进入 [GPT](../../nanochat/gpt.py)，按 [头维度定义](../../nanochat/model_config.py) 区分 QSA 双倍头宽和 GDN 基础头宽。另查 [本地 QSA](../../nanochat/attention/qsa.py) 的训练代理梯度与 qsa_reference_graph 离散参考图，分开记录索引器梯度、更新范数、并列选项和候选召回率。完整权重、实际训练目标未对齐前禁止宣称复现。
2. 在层数可整除的相同宽度模型上比较全 GQA、GDN 与 GQA 交错、GDN 与 QSA 交错。保持首尾可检索层位置可追踪，分别考察 1∶1、3∶1 及末层强制全局检索。对每个模型配平 token 和计算预算，记录独立种子、损失、远距答案准确率、证据进入 Top-K 的比例和误差分布。若索引有召回但答案错，分查主注意力与生成。
3. 长度最少跨过 4 的整组边界、2048 的筛选边界和模型上限。用整段、切块、单步和中断恢复逐层比对状态。训练反向另查 [QSA 训练审计](../../scripts/qwen4_qsa_training_audit.py) 与 [公式回归](../../tests/test_qwen4_attention_formula.py)。短序列优于基线不能推出 12K、128K、1M 一致受益。
4. 官方模型卡写原生 1048576，位置上限与之相符。能否从第一步使用目标长度、是否通过跨段推理和多证据检索，需分别拿到训练日志和独立实测。本次只核实发布与实现，未运行上游权重、GPU 性能或同权重门禁。
