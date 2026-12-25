# BASE

scripts/base_train → nanochat/dataloader → GPT.forward → MuonAdamW。检查下一位置标签、因果可见性、独立文档边界和 -1 忽略位。不要把后训练 -100 直接用于 BASE。独立文档并不自动重置位置。正式 FIM 率 0.1，片段重排后仍按有效目标计。输入嵌入、输出头、注意力、SwiGLU 和残差通过同一标量损失反传。多微批需要对有效目标总量归一，不能简单平均短批和长批。

BASE 学习率阶段为 0→5% 预热、到 70% 保持、末端到峰值一成。检查非有限梯度、全局裁剪、AdamW 与矩阵参数分组、衰减和恢复。核查点包括 test_optimizer_gradient_policy、test_optimizer_numeric_audit、test_document_boundaries、test_base_four_step_resume。小模型轨迹覆盖 MHA 含 dropout 和 DSA，不能代替大模型深层梯度统计。

|诊断|覆盖与限制|
|---|---|
|训练损失与困惑度|记录 loss_nats_sum、有效目标、每目标损失，纯 CE 且安全时记录 exp(loss)，混合辅助项不冒充困惑度|
|验证|初始同指纹 BPB 与后续 BPB，固定字节分母。不同 tokenizer 的 PPL 不宜直接横比。验证 CE 和所有来源分损失未统一|
|梯度与参数|global_grad_norm、学习率、低频参数组前缀范数、差值与比例。不是每层全参数。异常梯度用失败注入回归|
|激活与注意力|部分门控探针及独立诊断。常规训练未统一记录激活 RMS、logit RMS、注意力熵、逐域 loss spike 与逐层更新，仍待补|

第一步应按真实验证曲线和来源分层检查学习率、重复率、特殊字符与异常批。短跑中 BPB 改善不能保证对话、知识或跨域泛化。
