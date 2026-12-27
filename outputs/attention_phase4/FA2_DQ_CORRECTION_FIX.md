# FA2_DQ_CORRECTION_FIX

在 64×64 有界张量原型中，使用实际保存的 BF16 O 计算减项，相对原 FA2 再现 2/4/3 个 dQ 超差。加入源码对应的 BF16 dS 转换后，相对原 FA2 降为 0/0/0；相对 Math 则为 45/51/56。直接采用保存输出及 dS 转换无法通过 Math 门禁。用 FP32 分块重建 LSE 和输出、保留 FP32 dS 的路径通过三个受控样本。原型使用 PyTorch CUDA 算子，尚未移植到生产融合内核。

父提交 `6b2466303758e5ff3bd4efd58a2597b3d35991d9`。实际扩展 SHA256 `8ca052bf2d3f53baa629e22749b9622a95273c5bffb5f06cd24768ef63f65807`。上游 backward 源文件 SHA256 `bbfa29e50d509c08de34a9766adda45fc6edba884ef00afc5ad21a36255fd58e`。原容差 `atol=0.001, rtol=0.05`。

WSL 复现命令

```bash
python -m scripts.audit_fa2_residual_dq outputs/attention_phase3/fa2-repeat outputs/attention_phase4/ds-control
```

[环境及源码身份](environment.txt) · [误差明细](ds-control/tiles.json) · [坐标](ds-control/residuals.csv) · [运行日志](ds-control.log)
