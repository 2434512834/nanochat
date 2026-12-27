# FA2_ROOT_CAUSE

默认 512 Token 布局有 1 个 dQ 坐标跨次变化，确定性 FA2 三种布局各 100 次均逐位稳定。确定性 FA2 相对 Math 的 dQ/dK/dV 超差依次为 45/10/4、51/22/11、56/20/17，最大绝差 0.015625。

FP64 Softmax VJP 中仅将减项 Σ(dO×O) 的 O 替换为 FA2 保存的输出，相对实际 FA2 的 dQ 超差从 46/51/56 降到 2/4/3。独立只对 dV 分支舍入概率，dV 对实际 FA2 的超差从 5/12/16 降到 0/0/0。证据定位到反向减项和 dV 的概率操作数。尚无具体 CUDA 指令或原子归约次序证据。

逐 batch、序列位置、head、通道坐标及误差分布见分阶段 JSON。重复测试的 64 Token 区间和原始张量见复跑目录。

基线 `9ef7df77db23856f10c87d9017ba88307e6391b1`。WSL、RTX 4060 Ti、PyTorch 2.9.1+cu128、CUDA 12.8、FA2 2.8.3、FLA 0.6.2。本阶段只新增分阶段诊断脚本及报告，复用了既有本地复跑脚本。使用原 `atol=0.001, rtol=0.05` 作算子梯度比较。未执行的项目没有本阶段误差或测试日志。

执行命令（WSL，原 FA2 环境）

```bash
python -m scripts.audit_fa2_dq_determinism --output outputs/attention_phase3/fa2-repeat
python -m scripts.audit_fa2_precision_stages outputs/attention_phase3/fa2-repeat outputs/attention_phase3/fa2-stages.json
```

[重复运行 JSON](fa2-repeat/summary.json) · [分阶段原始 JSON](fa2-stages.json)
