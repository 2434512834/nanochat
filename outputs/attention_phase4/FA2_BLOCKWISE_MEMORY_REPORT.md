# FA2_BLOCKWISE_MEMORY_REPORT

原型每次使用最多 64×64 Q/K 分块，在线归并 LSE 和输出，再遍历 K tile 累加梯度。状态与序列长度线性相关，逐 tile 诊断使用 Python 循环。尚未完成融合内核，也未进行 512/2048/4096/8192 的峰值内存测量。

父提交 `6b2466303758e5ff3bd4efd58a2597b3d35991d9`。实际扩展 SHA256 `8ca052bf2d3f53baa629e22749b9622a95273c5bffb5f06cd24768ef63f65807`。上游 backward 源文件 SHA256 `bbfa29e50d509c08de34a9766adda45fc6edba884ef00afc5ad21a36255fd58e`。原容差 `atol=0.001, rtol=0.05`。

WSL 复现命令

```bash
python -m scripts.audit_fa2_residual_dq outputs/attention_phase3/fa2-repeat outputs/attention_phase4/ds-control
```

[环境及源码身份](environment.txt) · [误差明细](ds-control/tiles.json) · [坐标](ds-control/residuals.csv) · [运行日志](ds-control.log)
