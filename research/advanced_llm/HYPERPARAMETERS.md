# 配方与适用边界

完整示例见 [A1](../../configs/advanced_llm/A1.json)、[A5 12K](../../configs/advanced_llm/A5_12k.json)、[A6](../../configs/advanced_llm/A6.json)、[A9](../../configs/advanced_llm/A9_extended.json)。类型及组合规则由 [config.py](../../advanced_llm/config.py) 执行。拒绝 JSON 重复键、未知字段、把布尔值当数值、非有限值、不兼容参数和隐式多进程。每次保存原始有效配置快照、代码摘要与训练数据身份。配置字段之外的内核行为见 [注意力](ATTENTION_RESEARCH.md)。

|组|配置解释|
|---|---|
|model|layers 的顺序决定深度，dense 按 heads / kv_heads 区分 MHA、GQA、MQA。width 可整除 heads 且头宽为偶数。hidden、activation、dropout、context、vocab 显式指定。context 同时决定实际 BASE 每条序列长度与推理上限|
|model.position|native 配 base、fraction，另支持 linear、ntk、yarn、nope、alibi。NTK 是静态缩放。YaRN 需要原参考长度和频段阈值，温度在 QK 归一化之后施加。ALiBi 为显式二次掩码，限制 4096 和二的幂次头数。使用缩放的模型不计入原生长窗|
|稀疏与循环|sparse_k 是 token 预算，QSA 按四个一组，DSA 目前要求全 DSA 且 Q 与 KV 头数一致。gdn_chunk 是并行扫描外块长。小块内核存在串行执行分支。部分旋转、ALiBi 或 YaRN 与稀疏层组合直接拒绝|
|model.experts|count、shared、top_k、width、balance、capacity_factor。count=0 禁止非默认专家项。router=learned，score=softmax，dtype=float32。capacity_factor=0 不截流。当前限定本地调度，带填充的 SFT 禁止开启 MoE|
|残差|residual 可设 standard、learned、attention、attention-gated、streams。span 额外跨层连接，gated 依赖 span，和非标准 residual 互斥。原生块固定 Pre-RMSNorm，Dense QK Norm 生效。Post-Norm、LayerNorm 等未统一开放|
|training|stage 取 base 或 sft。AdamW 权重矩阵衰减、向量不衰减。lr、beta1/2、eps、decay、clip、warmup、min_lr_ratio、steps、seed、save_every、loss_chunk、recompute 可设。调度为 cosine。支持 float32、bfloat16，FP32 主参数。拒绝 FP16 或静默改精度|
|批次|单 Rank。输入槽为 micro_batch × accumulation × context。有效监督数由每次真实掩码统计，空窗口报错。每次计数包含完整更新。SFT 的填充不计入有效目标|
|data|lccc_base 的 train、val 首个分片，训练时显式传入根目录，train_rows、val_rows 与 val_batches 控制样本和评估数量。rustbpe_train 仅在训练分集新建研究词表，不覆盖正式词表。当前并非多来源加权训练|
|evaluation|chunk、max_new_tokens、seed、long_tasks、web、reasoning。温度固定为 0，seed 用于合成检索题，训练 seed 独立。SFT 通过 web、reasoning 选择课程。正式偏好、蒸馏与 RL 的独立检查见 [训练策略](TRAINING_STRATEGIES.md)|

`--device`、`--dataset`、`--out`、`--resume`、`--sft-from`、`--stop-after` 是执行层参数。归档记录相对语料路径、内容身份、父步骤指纹、运行精度与设备，绝对目录可移植。尚未把所有稳定入口的超参数转换为这套 schema。不接受空壳参数来假装实现。
