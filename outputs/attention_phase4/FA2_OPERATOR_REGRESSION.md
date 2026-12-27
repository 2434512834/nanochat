# FA2_OPERATOR_REGRESSION

重放三种原布局的已保存输入，每组原 FA2 确定性梯度与阶段 3 张量逐位一致。有界原型以 FP32 重建、FP32 dS 和 FP32 dV 概率时，对 Math 的 dQ/dK/dV 三组均零超差。原型覆盖固定因果 BF16 packed MHA。本阶段未执行修复内核 100 次回归、window、dropout、GQA/MQA 或独立前向验收。

父提交 `6b2466303758e5ff3bd4efd58a2597b3d35991d9`。实际扩展 SHA256 `8ca052bf2d3f53baa629e22749b9622a95273c5bffb5f06cd24768ef63f65807`。上游 backward 源文件 SHA256 `bbfa29e50d509c08de34a9766adda45fc6edba884ef00afc5ad21a36255fd58e`。原容差 `atol=0.001, rtol=0.05`。

WSL 复现命令

```bash
python -m scripts.audit_fa2_residual_dq outputs/attention_phase3/fa2-repeat outputs/attention_phase4/ds-control
```

[环境及源码身份](environment.txt) · [误差明细](ds-control/tiles.json) · [坐标](ds-control/residuals.csv) · [运行日志](ds-control.log)
