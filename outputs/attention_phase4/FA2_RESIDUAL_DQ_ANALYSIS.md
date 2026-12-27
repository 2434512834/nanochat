# FA2_RESIDUAL_DQ_ANALYSIS

保留原 2/4/3 个坐标及各对照值。坐标 (batch, query, head, channel) 为 (0,5,1,19) 和 (0,14,1,50) 的残差在三个布局共有，均在首个查询块。单独反转原型的 K tile 顺序未改变超差计数。保存输出固定后只添加 BF16 dS 转换，九个残差均进入原容差。结果定位了足以解释这九项超差的操作，尚未逐指令证明等价。逐坐标 K/V、内部 LSE、原生部分 dQ 另行观测未执行，保留了原始输入和可复现的坐标。

父提交 `6b2466303758e5ff3bd4efd58a2597b3d35991d9`。实际扩展 SHA256 `8ca052bf2d3f53baa629e22749b9622a95273c5bffb5f06cd24768ef63f65807`。上游 backward 源文件 SHA256 `bbfa29e50d509c08de34a9766adda45fc6edba884ef00afc5ad21a36255fd58e`。原容差 `atol=0.001, rtol=0.05`。

WSL 复现命令

```bash
python -m scripts.audit_fa2_residual_dq outputs/attention_phase3/fa2-repeat outputs/attention_phase4/ds-control
```

[环境及源码身份](environment.txt) · [误差明细](ds-control/tiles.json) · [坐标](ds-control/residuals.csv) · [运行日志](ds-control.log)
