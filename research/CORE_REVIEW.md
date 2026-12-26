# 按原表顺序的第一组源码复核

本轮只读外部源码。在各项目页保存 GitHub 文件 blob 标识，链接使用本次读取的分支路径。源码提供实现证据，速度、显存和收敛只报告本地同条件测量。下列项目没有在本机执行上游训练。

## 001 · nanoGPT

Karpathy 在 [README](https://github.com/karpathy/nanoGPT) 中已引导读者转向 nanochat。访问时仓库未归档，默认分支最近提交日 2025-11-12。适合作简单训练对照。以下结论限于 master 的 [模型](https://github.com/karpathy/nanoGPT/blob/master/model.py#L29-L193)、[OpenWebText 处理](https://github.com/karpathy/nanoGPT/blob/master/data/openwebtext/prepare.py) 和 [训练脚本](https://github.com/karpathy/nanoGPT/blob/master/train.py#L113-L331)。

|要核实的环节|上游实际路径|本地判断|
|---|---|---|
|数据、分词|OpenWebText 准备脚本用 GPT-2 编码，追加文档结束符后写二进制。get_batch 对 memmap 随机取连续窗口并移位一格|中文语料用 Rust BPE 与显式文档掩码。拼接文档时只加结束符不能保证注意力隔离|
|模型、硬件|decoder 使用学习位置嵌入、预归一化、MHA、GELU、输入输出共享。优先 SDPA，也有显式三角屏蔽|本地 d6 高基数 RoPE，GQA 和分离输出头。若试共享要同时调整优化器分组与检查点，先计共享梯度影响|
|更新、精度、稳定性|AdamW 依参数维度区分衰减，预热再余弦衰减。BF16 可用则优先，FP16 配 GradScaler。先反缩放再裁剪，最后一步微批同步 DDP|保留更新前归约和非有限保护。微批目标数不等时，应按整窗有效目标加权。2 个目标均值 2 与 6 个目标均值 4，简单均值为 3，按目标计应为 3.5|
|恢复、评测|estimate_loss 分别采样 train 和 val。保存点包含模型、优化器等，未在该保存路径看到下一次抽样所需的完整 RNG、预取批和 scaler 组合|维持 [本地四步试验](../tests/test_base_four_step_resume.py)。不可用下降的训练损失抵扣抽样顺序变化|

处置 E 限于恢复与文档边界。没有移植随机窗口。权重共享列 F，按 d6 的 32768 × 768 计算，少存一张 FP32 参数表的理论净额 96 MiB，另有梯度和矩状态变化。实测显存、中文质量和步速尚无结论。

## 002 · Karpathy nanochat

[上游项目](https://github.com/karpathy/nanochat) 与本地工作区分别识别。查询时未归档，记录的默认分支最近活动为 2026-07-03。[训练入口](https://github.com/karpathy/nanochat/blob/master/scripts/base_train.py#L330-L541) 用 get_tokenizer、token 字节表和 BASE 参数初始化，有限验证预算计算 BPB，另有 CORE 与采样。循环在每个微步执行反传，按累积数归一化，最后记录的 train_loss 取自末个微步。保存的平滑损失属于日志 EMA，不能据此当成 EMA 模型权重。

- [GPT 实现](https://github.com/karpathy/nanochat/blob/master/nanochat/gpt.py#L28-L151) 中可查注意力头与 KV 头整除校验、RoPE、RMSNorm、QK 归一化及非绑定输出。分组注意力减少 KV 容量的前提是后端没有实体化重复 KV。以真实 [GQA 结果](../实验报告/研究对照/BENCHMARK_RESULTS.md) 判定路径支持情况。
- [数据加载器](https://github.com/karpathy/nanochat/blob/master/nanochat/dataloader.py#L25-L124) 按 Parquet 行组取文档，采用 BOS 与 best-fit 打包。其文档标注近似恢复。上游用最后文件作验证集的约定不适合本地显式 train/val 与多文件去污染。
- [优化器](https://github.com/karpathy/nanochat/blob/master/nanochat/optim.py) 对词表等参数用 AdamW，对矩阵做动量和正交化。精度需区分低精度激活、矩状态和写回。上游没有为本地 Torch 2.5.1 环境提供兼容保证。本地在保留编译图的同时修复 eager CUDA 的标量类型。
- 处置 A 限于按字节评估与混合优化器，E 限于本地显式语料身份和目标计数。未将上游学习率、硬件预算或成绩带入本地。实测单卡全 AdamW 吞吐较高，但固定预算下验证更差，保留原基线。

## 003–010 · 专项复核

|项目与入口|源码观察|优先验证的差异|
|---|---|---|
|[003 llm.c](https://github.com/karpathy/llm.c/blob/master/train_gpt2.cu#L297-L414)|CUDA GPT-2 保存 FP32 主副本开关和两次舍入 RNG。均匀 B×T 样本按累积总量缩放，[恢复](https://github.com/karpathy/llm.c/blob/master/train_gpt2.cu#L1270-L1340)回到分片与样本索引|F。若给 BF16 权重加主副本，先测极小更新、舍入状态重放与额外占用|
|[004 MiniMind](https://github.com/jingyaogong/minimind/blob/master/trainer/train_pretrain.py#L24-L160)|[模型](https://github.com/jingyaogong/minimind/blob/master/model/model_minimind.py)可配置分组头、RoPE、RMSNorm 和 SiLU。分布式采样、自动混合精度、AdamW、梯度裁剪与按 epoch 重设随机种子。导出半精度文件与 lm_checkpoint 路径不同|F。最后不足累积次数时仍使用固定分母。未据此推断所有配置均出错。补查原始数据尾批与独立验证策略|
|[005 Steel-LLM](https://github.com/zhanshijinwat/Steel-LLM/blob/master/pretrain_modify_from_TinyLlama/pretrain/pretrain_steel_llm.py)|Lightning Fabric、PackedDataset、FSDP、按微步放大 warmup、AdamW、裁剪、验证和保存。源码带作者本机恢复路径，参见[技术报告](https://arxiv.org/abs/2502.06635)|F。只借鉴中文混合数据计账。需核分词器版本、训练验证分片及恢复跳样|
|[006 GPT-NeoX](https://github.com/EleutherAI/gpt-neox/blob/main/megatron/training.py)|train.py 转入训练模块，显式累积并带多数据源评测。调度与 DeepSpeed 配置共同决定更新次数|D。先核对溢出跳步时的调度、验证频次和进度计数|
|[007 Megatron-LM](https://github.com/NVIDIA/Megatron-LM/blob/main/pretrain_gpt.py#L218-L280)|取批同时传递 labels、loss mask、注意力 mask、位置和打包信息。训练器另管 consumed samples|D。仅把掩码和消费位置纳入单卡回归，不能复制大集群切分配置|
|[008 TorchTitan](https://github.com/pytorch/torchtitan/blob/main/torchtitan/train.py)|ConfigLoader 解析后由配置创建 Trainer，入口负责早期失败时仍能记录故障|F。入口不能证明优化器和分片策略已生效，下一轮追具体 Trainer 与 recipe|
|[009 OLMo-core](https://github.com/allenai/OLMo-core/blob/main/src/olmo_core/train/trainer.py#L986-L1048)|状态包括加载器、全局步、RNG 和回调对象。恢复时考虑库版本与 rank 条件|F。给跨版本恢复打上明确的可重放等级，扩展本地四步测试到回调状态|
|[010 nanotron](https://github.com/huggingface/nanotron/blob/main/run_train.py#L54-L104)|把已消费样本与各数据目录累计使用的 token 带入分阶段取数|C。补来源消费账本前须决定跨阶段允许的重放比例，以及重分片时如何迁移|

003–010 尚有按模型版本追查全部精度、优化器、数据、分词和评测协议的工作。专项复核不算 17 项全验收。
