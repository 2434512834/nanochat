# 修复记录

| 缺陷 | 产品改动 | 回归 |
| --- | --- | --- |
| BUG-001 | [nanochat/optim.py](../../nanochat/optim.py) 将 LR 和权重衰减的执行范围检查合并到首次 collective 前的输入检查，同步各 rank 的校验失败。 | [tests/test_optimizer_gradient_policy.py](../../tests/test_optimizer_gradient_policy.py) 覆盖溢出、NaN、负值和单 rank 异常。 |
| BUG-002 | [nanochat/loss_eval.py](../../nanochat/loss_eval.py) 以 `reshape` 展平可能有 stride 的目标和 loss。 | [tests/test_loss_eval.py](../../tests/test_loss_eval.py) 对照计算 BPB 的精确值。 |
| BUG-003 | [nanochat/engine.py](../../nanochat/engine.py) 扩大既有 FP64 偶发路径，防止 FP32 先做中心化时丢失概率。 | [tests/test_engine.py](../../tests/test_engine.py) 在 CPU/CUDA 比较完整概率和掩码。 |
| BUG-004 | [nanochat/hardware_metrics.py](../../nanochat/hardware_metrics.py) 解析隐式 CUDA 设备。 | [tests/test_hardware_metrics.py](../../tests/test_hardware_metrics.py) 核对参数、梯度和状态存储分项。 |

本轮改变了上述 4 个产品文件和 4 个回归测试文件。未提交、未推送。原始 LCCC 数据和既有检查点均在审计目录之外。
