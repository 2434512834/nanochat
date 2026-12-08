# 已确认缺陷

| 位置与根因 | 修复前复现和影响 | 修复与对应回归 |
| --- | --- | --- |
| `scripts/base/base_train.py`、`scripts/mid/mid_train.py`、`scripts/rl/chat_rl.py`、`scripts/preference/chat_dpo.py`。裁剪范数未参与更新前的判定，DPO 原判定在参数同步前 | FP32 梯度 `[1e30, 1e30]` 有限，原生裁剪范数为 Inf，裁剪后的梯度为 `[0, 0]`。检查裁剪后的梯度会放行空更新 | 裁剪路径将预裁剪范数的有限性纳入跨 Rank 判定，未裁剪路径保留逐参数检查。测试覆盖 CPU/CUDA、FP32/BF16 和正常范数 5 到 1 的裁剪 |
| `scripts/base/base_train.py`。全局监督权重为零时以 1 替换分母 | LCCC-base 真实 BASE CLI 配置前缀占比 1、权重 0，仍记录 loss 0、完成一步并写出 model、optimizer 和 meta checkpoint | 全局权重非正或非有限时在优化器更新前报错。集成测试确认没有 step checkpoint |
| `tasks/loss_eval.py`、`tasks/base/base_eval.py`。计分位置 NaN 可以流入标量 BPB，held-out 报告使用预估 slot | 一个有效字节目标的 NaN loss 会直接返回 NaN。监督行含零字节结构 token，与有效字节样本数不同 | 完成全局 NLL 与字节归约后检查有限性，分开报告输入 slot、监督行和 token、计分行和 token、有效字节。双 Rank 夹具验证输入 9 slot、3 监督 token、2 计分 token、5 字节 |
| `tasks/base/base_eval.py`、`scripts/base/base_train.py`。固定采样预算超出 checkpoint 的上下文 | LCCC-base 训练的 T=32 checkpoint，25-token prompt 请求 16 token，CPU 和 CUDA 都在生成前报错 | 诊断采样保留 BOS，超长 prompt 保留后缀，生成预算按剩余上下文限制。T=32 的原场景预算变为 8。加入 5 个边界测试，真实 checkpoint 的条件、无条件生成均完成 |
| `data/base/prepare_pretrain_data.py`。输出目录的词法路径未消除 `..` | 从仓库运行真实测试集转换，传入 `../audit-lccc-heldout`，实际位于仓库外的输出被拒绝 | 规范化词法路径，同时独立核验符号链接解析后的真实路径。测试覆盖上级目录输出允许、指回仓库路径仍拒绝。 |

全部问题在当前工作树修复。BPB 报告新增字段，原有 BPB 值字段和训练格式保持原语义。
