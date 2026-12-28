# 训练精度审计记录

## 修改前发现

- FP32 默认路径允许 CUDA TF32，无法把严格 FP32 与 FP32-TF32 作为两个明确实验识别。
- BF16 与 FP8 路径已有部分运行支持；FP8 仍需要针对实际 GPU、算子和模型形状执行预检与数值验证。
- checkpoint 中虽有精度策略，缺少统一的实际精度报告，无法直接核对矩阵模式、FP8 层数和优化器状态 dtype。
- 上一轮删除 FP16 后，历史 FP16 checkpoint 解析也被拒绝。历史权重读取需要与新训练的 FP16 拒绝分开处理。
- 当前机器没有可导入的 PyTorch、pytest 或可用的 `nvidia-smi`，因此无法完成 CUDA 运行审计。

## 本轮处理

- 将 FP32 矩阵模式明确分为 `strict` 和 `tf32`；FP32 默认严格模式，显式 TF32 请求检查 CUDA 能力并设置、回读 PyTorch 后端开关。
- BASE 和 SFT 共用精度策略解析，并在日志及 checkpoint 保存 `precision_report`。报告记录请求与实际计算 dtype、TF32 模式、FP8 配置及层数、优化器状态 dtype 和设备能力。
- FP8 预检增加 E4M3 激活及权重、E5M2 输出梯度的缩放和饱和诊断。实际 FP8 训练仍需目标 GPU 验证。
- 新训练配置继续拒绝 FP16；历史 FP16 checkpoint 的模型配置与权重可用于评估读取，训练恢复继续拒绝。
- 提供四组同预算 BASE 实验计划及指标收集入口。没有执行的实验标记 `NOT_RUN`。

## 尚需 GPU 实测

需要在目标硬件运行 FP32、BF16、FP8、FP32-TF32 的 BASE 与 SFT 冒烟测试、checkpoint 恢复、FP8 前后向误差和性能对比。后端开关只能证明允许 TF32，是否实际选用 TF32 内核需要 profiler 或内核级证据。当前环境不能给出这项结论。
