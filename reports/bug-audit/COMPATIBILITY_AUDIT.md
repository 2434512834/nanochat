# 当前格式兼容性

本轮以当前格式为验收目标。检查 model_config、权重命名和形状、tokenizer 指纹、optimizer/scheduler 恢复契约、部署文件集合及摘要。相关回归覆盖拒绝 vocab、tokenizer、结构、步号或摘要不匹配的输入。

新 Base 到当前 SFT 的上下文升级与 GQA 投影继承均已执行。项目的 PyTorch/TorchAO BF16/INT8 路径在已验证 Linux 镜像中可用，跨 GPU 型号、Windows 部署及其他框架未验证。
