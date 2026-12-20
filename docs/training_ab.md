# 单卡训练对照实验

在 WSL 的项目根目录运行。每次实验使用独立输出目录，同名文件会覆盖。

```bash
python -m scripts.bench_training_ab --optimizer nanochat --host --profile 2 \
  --a recompute --b plain --out outputs/training_ab_host
```

A 为基线，B 为候选。plain 使用整批损失，chunk 按 --chunk 个 token 分块计算损失，recompute 使用整块激活重计算。比较分块时将 --chunk 设为小于 batch × seq。默认使用融合 AdamW，--optimizer nanochat 使用项目优化器和 0.02 倍初始学习率。每次重新设定种子，重建相同配置的 GPT 与空优化器状态，重放相同随机 token。默认输入驻留显存，--host 加入锁页内存到 GPU 的传输。两者均不含分词、磁盘读取和数据打包。

默认 3 轮 ABBA，每次预热 5 步再测 20 步。编译或时钟仍不稳定时增加 --warmup、--steps 和 --rounds。墙钟覆盖整个计时段并在边界同步，CUDA Event 记录当前流相邻训练步边界之间的时间，可能包含等待 CPU 提交的空闲时间。峰值为 PyTorch 已分配显存。--profile N 另跑两组，各采集 N 个活跃步，在 a/ 和 b/ 下生成 trace.json 和 operators.txt。

report.json 保存配置和逐次测量，report.md 给出摘要。各方案吞吐按各自的每步墙钟中位数计算。每轮加速比使用该轮 A 的两次耗时之和除以 B 的两次耗时之和，最终取各轮变化率中位数。少于三轮或变化方向不一致时不作提速判断。2% 和 5% 是经验阈值，结合墙钟变异系数和各轮结果判断，不能当作显著性检验。

默认独立检查前两步的损失、梯度和参数变化，--check-steps 可扩大范围，CPU 快照内存随步数增加。所有计时步的损失与首轮 A 对齐。数值超差时写报告并退出 1。短期对照不能证明长期收敛一致。新增实验方案时在 build 中设置单一变量并扩展 CLI 选项，保持 update 和计时边界一致。
