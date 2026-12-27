# FA2_PERFORMANCE

前置生产算子和整模型门禁尚未通过。本阶段未执行性能、显存、架构排名、CUDA Graph、Checkpoint、239 项回归和最新全仓测试。

父提交 `6b2466303758e5ff3bd4efd58a2597b3d35991d9`。实际扩展 SHA256 `8ca052bf2d3f53baa629e22749b9622a95273c5bffb5f06cd24768ef63f65807`。上游 backward 源文件 SHA256 `bbfa29e50d509c08de34a9766adda45fc6edba884ef00afc5ad21a36255fd58e`。原容差 `atol=0.001, rtol=0.05`。

WSL 复现命令

```bash
python -m scripts.audit_fa2_residual_dq outputs/attention_phase3/fa2-repeat outputs/attention_phase4/ds-control
```

[环境及源码身份](environment.txt) · [误差明细](ds-control/tiles.json) · [坐标](ds-control/residuals.csv) · [运行日志](ds-control.log)
