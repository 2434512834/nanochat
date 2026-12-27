# 严格续训复测

RTX 4060 Ti，单设备，SDPA，seed 42，梯度累积 2，学习率 0.0001，4 次真实优化器更新。A 连续 4 步；B 在第 2 步成功保存后退出、重启到 4；C 在第 1、2 步保存后分别退出重启。每次新进程都从相同源身份及固定训练计划开始。未缩短调度总步数。每个更新对照模型、优化器侧完整状态及 trial 中的实际输入、损失、非空梯度和 LR。张量 dtype 与 torch.equal、结构与标量精确比较，未调整容差。数据位置和 RNG 按既有阶段状态保存，未单独推断未持久化字段。

|方案|A 对 B|A 对 C|缩放状态|
|---|---|---|---|
|BF16|精确|精确|原路径|
|INT8 QAT|精确|精确|EMA、amax、阶段|
|INT4 QAT|精确|精确|EMA、amax、阶段|
|FP8|精确|精确|每次动态计算|
|MX-FP4|精确|精确|逐块动态计算|

证据 retest/*.log 及 A/B/C 的 trial 和 checkpoint。INT 配置第 1 步观察，第 2 步启用动态假量化，第 4 步使用先前 EMA 冻结，记录最近 16 个最大绝对值。对称零点为空，非对称另有单测。MX 训练产物另用 BF16 FFN 打包并验证 xmxtrained.json。原生 FP8 训练权重仍供续训，未冒充 FP8 打包推理。

```bash
for recipe in bf16_baseline int8_qat int4_qat fp8_training mx_fp4_qat; do
 python -m scripts.quant_resume --source "$SRC" --step 256 --device cuda --recipe "$recipe" --output "$OUT/$recipe"
done
python -m scripts.cpt_train --source-dir "$SRC" --source-step 256 --train "$C/calibration.jsonl" --validation "$C/development.jsonl" --output-dir "$OUT/cpt" --device cuda --steps 4 --save-every 1 --accumulation-steps 2 --seed 42 --lr 0.0001 --attention-backend sdpa --cuda-graph off --compute-dtype bfloat16 --quant-config "$C/int4_qat.yaml"
```

中断后保持相同参数并追加 --resume-step 2（以实际已提交的步为准）。导出时指定 --source "$OUT/cpt" --step 4 --config "$C/int4_qat.yaml"。蒸馏额外实测 CPU FP32 教师与 FP32 主权重 INT4 学生，T=2、软目标 0.5，使用同一源模型与词表，两份合成复述数据。四步后 forward、reverse、topk 验证损失 1.99616440、1.99616465、4.04231764。仅验证训练路径。证据包 cpu.yaml、kd_*.log 和相应 meta 中保留设置。
