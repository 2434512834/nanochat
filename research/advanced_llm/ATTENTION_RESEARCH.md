# 注意力与位置编码

[上游 Qwen4](QWEN_RESEARCH.md) · [DeepSeek](DEEPSEEK_RESEARCH.md) · [论文](PAPERS_DATABASE.md) · [本地装配](../../advanced_llm/model.py)

|研究路径|历史信息、实现与当前边界|
|---|---|
|A0、A1、A2|按查询头保留全历史，KV 从 4 头变 2 头。A2 同时改基数和旋转比例，不能单独归因。设 1 个 KV 头可测 MQA。512 时 A1 主缓存 0.5 MiB，比 A0 减半。SDPA 首步记录了 Flash 前反向|
|A3|第 1、3 层为 [GDN](../../nanochat/attention/gdn.py)，第 2、4 层为全历史 GQA。每层保留 FP32 矩阵状态和三步卷积历史。遗忘后按预测误差写入，非无损。使用 [块并行](../../nanochat/attention/delta_chunk.py) 与逐步递推。本轮外块 128，GPU 小于 8 个 token 用逐步路径。未把 FLA 自动设为默认|
|A4|四个 [DSA](../../nanochat/attention/dsa.py) 层。索引 Q 与汇聚的 K 得分按头聚合，应用可见性后用稳定并列规则选 32 个 token，在候选 K/V 上算注意力。离散选择用代理梯度，反向不等于精确离散导数。主 KV 仍需全存，12K 时 24 MiB|
|A5、A7|三层 GDN 后接 [QSA](../../nanochat/attention/qsa.py)，按组建立索引。选 8 个完整四元组和不足一组的合法尾部，保留索引历史。此为本地 native 试验，宽度、头数、位置编码、索引梯度与上游不同。A7 同时启用 MoE|
|其他|稳定实现还有 MLA、滑窗、索引共享和其他混合算子。新配方当前只接受四种层名，未接入的组合明确拒绝。训练与解码由同一实例执行。QSA 与 DSA 的观察算子含 SDPA math，具体后端见每个 result 的 backend_ops|

## 位置与缓存验收

原生基数十万，部分旋转以实际旋转子空间宽度决定频率，未旋转通道保持原值。基于原有 split-half 符号约定。NoPE 令相位为零。静态 NTK、线性插值、YaRN、ALiBi 仅有短程机制测试。YaRN 温度放在 QK 归一化之后，ALiBi 显式遮蔽未来位置，未验证与外部模型权重互换。详见 [配置限制](HYPERPARAMETERS.md)。

九种 CPU 配方逐层确认已更新的投影、索引与 GDN 输入梯度，保存重载后比较全部参数和优化器状态。以未写区域 NaN/Inf 的 KV 做 31+33+31+1 分块，验证位置 96 和越界。另测 prefix 命中、复制到两条请求、连续批与独立生成。BF16 在每组验证序列尾位对比整段与分块，不将 Top-1 相同等同于各位置等价。[测试](../../tests/test_advanced_architecture.py) 及 [生命周期](../../tests/test_advanced_lifecycle.py)。

## 取舍

A3 与 A5 的缓存节约没有转成当前硬件上的加速。分组打分仍遍历历史，逐块算子启动、索引、反向重算均可能影响耗时。归因需 GPU 时间线与其他内核的同输入复测。每种分布目前只覆盖很小的宽度，CPU 另做 [四组搜索](benchmarks/search.json)。下一轮要在固定总层数、近似激活参数、相同种子和计算预算下分离全局注意力位置、占比与检索预算。
