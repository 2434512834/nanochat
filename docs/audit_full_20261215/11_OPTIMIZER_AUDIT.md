# 优化器审计

`GPT.setup_optimizer` 区分 embedding、LM head、value embedding、残差/标量、Smear/Backout 和 Muon 矩阵。AdamW 可按参数组保存 FP32 矩统计，Muon 路径包含动量、极分解迭代、方差归一及谨慎衰减。模型与测试用例核对参数组覆盖、上溢与缺失梯度、全局裁剪、gather 前后的状态和复用旧检查点策略。

Base 的 `--weight-decay` 命令选项实际用于 Muon，其 AdamW 采用自有默认衰减。SFT 的 Muon 默认不衰减，新训练的 AdamW 衰减可用 `--adamw-weight-decay` 控制。审计保留已有默认策略。

BUG-001 将无效组步进输入提前到所有更新与梯度归约之前校验。实测输入 `1e100` 由晚期溢出改为原子失败。测试覆盖对端 rank 注入异常。暂停恢复中的组状态对照见 [13_CHECKPOINT_AUDIT.md](13_CHECKPOINT_AUDIT.md)。
