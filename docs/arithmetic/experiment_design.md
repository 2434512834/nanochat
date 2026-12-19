# A/B/C 短程实验

使用正式中文分词器和 BASE，预训练入口读取既存的中文 LCCC Parquet。编译出的算术目标只交给 SFT。固定云机和种子，Tokenizer、BASE 训练一次，三个 SFT 臂共享一个 BASE checkpoint。答案、步骤、计划和校验的差异来自 typed messages，统一沿用现有区域交叉熵。

运行器锁定 3 次 BASE 更新、每臂 2 次 SFT 更新、microbatch 1、累计 2。最初四题队列实测无法装入一个 packed row，现改为两题队列。运行器用实际 Tokenizer 检查两题能在每一臂的一行内完整容纳。现有 packer 的 epoch 边界阻止在一行中跨周期拼接，因此三组可以得到相同题目曝光，即使监督 token 数不同。运行器最终比较各题实际消费次数和统计。C 的恢复实验从连续运行保存的第 1 步 checkpoint 创建独立分支，保留原来的 2 步学习率期限。

云端执行方式如下。先运行自动化测试，再启动短程入口。

```bash
python -m pytest -q -p no:cacheprovider -m 'not slow'
python -m experiments.arithmetic.arithmetic_run \
  --config runs/reasoning_smoke.yaml \
  --input-dir /path/to/raw \
  --pretrain-data /path/to/chinese_parquet \
  --run-dir /path/to/new_smoke_run
```

三组都以固定贪心、工具关闭的方式评估已见、开发和封存题。各个切片按运算类型和符号分组，统计正文正确率、严格答案正确率、计划和步骤、依赖和校验、完整成功、截断、重复和 EOS。短程用于验收链路和指标实现，准确率仅作为这组样本的观测。
