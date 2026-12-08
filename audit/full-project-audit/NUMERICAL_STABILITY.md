# 数值稳定性

- 梯度溢出复现在裁剪范数的平方归约阶段。改变的是优化器更新前的判断，正常有限范数继续走 PyTorch 原生裁剪。
- 保留既有 ignored hidden 的净化路径。覆盖普通、chunked、valid-only 和 chunked-valid-only，对照 PyTorch CE 的非均匀加权 loss、hidden、LM Head weight 和 bias 梯度。包含零权重、ignore index、大 logit 和低概率目标。
- 真实 CPU FP32、CUDA BF16 BASE 均走实际模型 backward、梯度裁剪和 AdamW。继续训练与恢复训练在各自设备和 dtype 内逐位一致。
- CUDA autocast 试验的显式转换和缓存两组，loss、梯度、更新参数最大绝对差均为 0。Liger 的空监督边界由套件覆盖，真实融合 kernel 数值对照及分布式 GPU 梯度未完成。
