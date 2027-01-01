# 第三方代码、模型与数据

- 本项目基于 Andrej Karpathy 的 Nanochat，保留原 MIT 许可及版权声明。 [Nanochat LICENSE](https://github.com/karpathy/nanochat/blob/master/LICENSE)
- Muon 优化器包含来自 Keller Jordan 的 modded-nanogpt 的改编。 [modded-nanogpt LICENSE](https://github.com/KellerJordan/modded-nanogpt/blob/master/LICENSE)
- `patches/fla-core-0.6.2/` 保存外部 Flash Linear Attention 的可选实验补丁。补丁与对应版本配套。 [Flash Linear Attention LICENSE](https://github.com/fla-org/flash-linear-attention/blob/main/LICENSE)
- LCCC 工作流使用用户提供的语料文件。对外分发语料、切片或产出模型前，核查下载版本及原始数据的许可和署名要求。 [CDial-GPT / LCCC](https://github.com/thu-coai/CDial-GPT)
- OASST2 数据集卡标注 Apache-2.0。偏好对导出工具从用户提供的 Parquet 读取。 [OpenAssistant/oasst2](https://huggingface.co/datasets/OpenAssistant/oasst2)
- MiniMind 是独立的对照项目。复现实验中的模型权重、数据和代码以各自版本所附条款为准。 [MiniMind](https://github.com/jingyaogong/minimind)

仓库的 [MIT LICENSE](../LICENSE) 适用于项目代码。使用外部分词器、模型权重、语料和评估资产时，保留其各自的来源版本、许可和署名。正式训练数据和模型制品按其各自的清单分发。
