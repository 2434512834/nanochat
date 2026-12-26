# 单卡 MoE 对照实验

[汇总 CSV](../gpu_summary_4060ti.csv) 合并了 [交替复测](../gpu_confirm_4060ti.csv)
和 [追加复测](../gpu_repeat_4060ti.csv)，均为每轮 8 步。追加复测的顺序为
`--cases both default qk both default both`。微批 4 下，默认配置 6 次中位数
127,581 tokens/s，局部编译注意力投影 4 次中位数 135,428 tokens/s，
再编译主干 RMSNorm 的 4 次中位数 138,297.5 tokens/s。此结论仅针对所测配置。
微批 8 同时编译两处只复测一次，参考价值较低。

基准入口为 [bench_gpu_ablation.py](../../scripts/bench_gpu_ablation.py)。仅在测速进程里切换设置，退出后不改变训练配置。WSL 下使用带 PyTorch 2.9.1+cu128、FlashAttention 2.8.3 和 Triton 的环境。

## 复测

```bash
OMP_NUM_THREADS=2 python -m scripts.bench_gpu_ablation \
  --cases plain default qk large_qk large_both large default both qk default large large_qk qk default \
  --steps 8 --rounds 5 --output gpu_confirm.csv
```

输出文件必须为新路径。每个配置重置同一随机种子、权重、优化器和数据。每次先预热一轮，再取五轮平均步耗时的中位数。重复配置汇总时再对各次吞吐取中位数。不同 steps 设置的末步损失不能直接比较。

模型为 4 层、512 维、8 头、4 专家 Top-2，每专家宽度 1024，词表 8192。BF16、Muon + AdamW，学习率固定在初始值的 2%。输入为显存中的随机 token，每条 1024 token、两段独立文档。每次更新处理 8192 token，微批 2、4、8 分别累积 4、2、1 次。计入梯度清零、训练前后向、路由统计和参数更新，不含数据加载、编译、捕获和验证。图回放使用正式训练的 GraphedTrainStep，优化器在图外。

## 结果文件

- [逐项对照](../gpu_ablation_4060ti.csv) 的 plain 是逐专家、SDPA、常规交叉熵和常规执行。grouped、fused、ce、sdpa 依次增加分组矩阵乘法、专家算子融合、融合损失和图回放。default 再切换到 FA2。eager 为 default 关闭图回放。首轮峰值在预热后重置，未计入图捕获，只比较吞吐。
- [矩阵分块](../gpu_tuning_4060ti.csv) 的 m128、n128、mn128 在专家前向和输入梯度上试验 128×64、64×128、128×128 的分块及对应流水设置。对照为 64×64。small 和 large 分别用微批 2 和 8。chunk 将损失按 1024 个位置分块，recompute 重算整层。此轮不同案例使用各自的捕获流，工作区可能累积，显存以复测为准。
- [局部编译](../gpu_compile_4060ti.csv) 的 norm 编译主干 RMSNorm，qk 编译注意力投影方法，包括 QKV 投影、旋转位置编码、QK 归一化和缩放，both 同时编译两处。large_ 前缀将微批改为 8。所有局部编译均保留图回放。
- [交替复测](../gpu_confirm_4060ti.csv) 与局部编译轮复用同一捕获流，peak_MiB 为每个案例从初始化至结束的 PyTorch 峰值分配，reserved_MiB 为峰值预留。样本包含图捕获阶段的分配。稳定性和训练质量需用真实语料另测。
