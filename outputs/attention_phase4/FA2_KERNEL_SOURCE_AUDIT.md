# FA2_KERNEL_SOURCE_AUDIT

已检查上游 v2.8.3 CUDA 树 `060c9188beec3a8b62b33a3bfa6d5d2d44975fab`、本地已安装 Python 接口和实际扩展。分别记录源码与编译扩展的 SHA256，尚无可复现构建证明两者逐字节对应。

实际 GPU trace 显示 `flash_fwd_kernel`、`flash_bwd_dot_do_o_kernel`、`flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel`、`flash_bwd_convert_dq_kernel`。实际反向为 BF16 head dim 64、64×128 tile，沿 K tile 并行。接口保存 Q/K/V、O、LSE、序列偏移和 RNG 状态。CUDA 源码中 dQ 使用 FP32 部分累加，确定性分支按 block 分开累加缓冲，最终转换内核合并。dK/dV 在主反向内核中计算。此 trace 实测确定性路径，默认路径差别来自源码检查。

父提交 `6b2466303758e5ff3bd4efd58a2597b3d35991d9`。实际扩展 SHA256 `8ca052bf2d3f53baa629e22749b9622a95273c5bffb5f06cd24768ef63f65807`。上游 backward 源文件 SHA256 `bbfa29e50d509c08de34a9766adda45fc6edba884ef00afc5ad21a36255fd58e`。原容差 `atol=0.001, rtol=0.05`。

WSL 复现命令

```bash
python -m scripts.audit_fa2_residual_dq outputs/attention_phase3/fa2-repeat outputs/attention_phase4/ds-control
```

[环境及源码身份](environment.txt) · [误差明细](ds-control/tiles.json) · [坐标](ds-control/residuals.csv) · [运行日志](ds-control.log)
