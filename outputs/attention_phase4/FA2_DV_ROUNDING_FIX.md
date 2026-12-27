# FA2_DV_ROUNDING_FIX

CUDA 源码先重建概率，再用 convert_type<Element> 转成输入类型供 dV GEMM 使用，acc_dv 在最终写回前保持累加精度。原型只在 dV 分支做对应 BF16 转换，相对原 FA2 的 dV 超差为 0/0/0；相对 Math 为 4/11/17。保留 FP32 概率的原型对 Math 为 0/0/0。

父提交 `6b2466303758e5ff3bd4efd58a2597b3d35991d9`。实际扩展 SHA256 `8ca052bf2d3f53baa629e22749b9622a95273c5bffb5f06cd24768ef63f65807`。上游 backward 源文件 SHA256 `bbfa29e50d509c08de34a9766adda45fc6edba884ef00afc5ad21a36255fd58e`。原容差 `atol=0.001, rtol=0.05`。

WSL 复现命令

```bash
python -m scripts.audit_fa2_residual_dq outputs/attention_phase3/fa2-repeat outputs/attention_phase4/ds-control
```

[环境及源码身份](environment.txt) · [误差明细](ds-control/tiles.json) · [坐标](ds-control/residuals.csv) · [运行日志](ds-control.log)
