# FA2_FINAL_RELEASE_GATE

**BLOCKED。** 对照实验确认保存输出、dS 转换和 dV 概率转换均能还原原内核与 Math 的数值偏差。显式分块 FP32 原型通过受控算子样本，当前分支尚无可启用的生产融合内核。生产默认后端、AdamW、损失、阈值及 FLA 均沿用基线。

父提交 `6b2466303758e5ff3bd4efd58a2597b3d35991d9`。实际扩展 SHA256 `8ca052bf2d3f53baa629e22749b9622a95273c5bffb5f06cd24768ef63f65807`。上游 backward 源文件 SHA256 `bbfa29e50d509c08de34a9766adda45fc6edba884ef00afc5ad21a36255fd58e`。原容差 `atol=0.001, rtol=0.05`。

WSL 复现命令

```bash
python -m scripts.audit_fa2_residual_dq outputs/attention_phase3/fa2-repeat outputs/attention_phase4/ds-control
```

[环境及源码身份](environment.txt) · [误差明细](ds-control/tiles.json) · [坐标](ds-control/residuals.csv) · [运行日志](ds-control.log)
