# 数值与恢复

**短程结论**　修复版 Muon 可以保留。常规 D32 两步有微小 BPB 差，在同一完整批量强制确定性并记录张量指纹时差异消失。尚未证明长期等价。

## A800 复核

|路径|chunk 0|chunk 4|解释|
|---|---:|---:|---|
|常规 BPB|3.901542675793784|3.901542749633440|绝对差约 7.384×10⁻⁸|
|确定性 BPB|3.9015425730911457|3.9015425730911457|本轮逐位相同|
|严格第 1 步梯度 / 更新后权重摘要前缀|9acdf490 / 2c5edcf5|9acdf490 / 2c5edcf5|检查完整 64 位十六进制串|
|严格第 2 步梯度 / 更新后权重摘要前缀|9579d1a2 / 32a28cb8|9579d1a2 / 32a28cb8|检查完整 64 位十六进制串|
|常规两步时间 s|37.59、37.95|37.56、38.15|各 128 个微批|
|严格两步时间 s|77.03、77.07|76.91、76.94|含确定性算子和跨设备张量摘要开销|

四个完整 D32 进程的两次更新各有 254727、254245 个有效目标。损失和分别为 2648651.15625、2620980.701171875。两档对应的学习率、梯度范数 1.71175313 与 1.64532125、裁剪系数 1 一致。场景、数据与形状见 [性能报告](benchmark_results.md)。[严格 0](../../outputs/final_cleanup/strict/0-c0-full/updates.json) 和 [严格 4](../../outputs/final_cleanup/strict/1-c4-full/updates.json) 包含实测字段。

每个梯度及参数按有序 dtype、形状、原字节计算 SHA256。开启 NANOCHAT_STRICT_REPLAY=1、CUBLAS_WORKSPACE_CONFIG=:4096:8 和 NANOCHAT_AUDIT_TENSORS=1。标准路径只比较已记录指标，没有完整梯度指纹。强制确定性和采样同时改变，不能将时间开销或 BPB 差归给某一个内核。未将审计强制模式作为新的吞吐默认。

[历史 A/A](../llm_training_audit/muon_a800/README.md) 中，两臂同为 0，第二步前输入、logits 一致而更新前已有 141 个梯度不逐位相同。这与本轮结果一起支持优先排查常规 CUDA 反向及并行归约顺序，尚不能指定唯一算子，也不能证明每个规模都无分块差异。

## 数学、精度和断点

- nanochat/optim.py 的 SHA256 为 66ed29b98a5b2bd51241be6f4c711181cee8dd0ce512545ea87b0d86d072a187，本轮未改优化器公式。FP64 独立参考、FP32 与 BF16 路径、非整块、梯度、优化器数值与原历史容差保留。测试计数见[回归报告](regression_results.md)。
- 实际 A800 权重、梯度、动量和二阶张量的 dtype 来自运行时对象。未将旧模型永久转精度。主参数 FP32 只适用于此 Embedding C 配置，不能外推到所有策略。
- A800 另用合并第一批并发改动后的 D32 快照执行四步受控恢复。每步 2048 输入 token，左臂固定 0，右臂固定 4 并重载自己的状态。逐项校验输入、logits、梯度、参数、优化器与 RNG。有效目标为 2034、2030、2025、2023，末步 Loss 10.1187829971，restored=true。证据见[恢复日志](../../outputs/final_cleanup/restore.log)。
- 四步恢复采用小批量受控比较，与完整批量两步预检分开。尚未执行完整批量跨进程长期恢复或生产多卡训练。没有放开跨档恢复或规避保存和验证约束。

```bash
TORCH_COMPILE_DISABLE=1 NANOCHAT_DTYPE=bfloat16 python -m scripts.muon_pair \
  --plan outputs/final_cleanup/plan.json --chunk 4 --resume --steps 4 \
  --data /hy-tmp/datasets/LCCC-Base/parquet/lccc_base --tokenizer /hy-tmp/lccc-bpe/tokenizer
```

