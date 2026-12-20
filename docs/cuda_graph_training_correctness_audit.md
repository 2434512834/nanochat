# F 路径训练一致性专项审计

范围为 WSL Linux 单卡 RTX 4060 Ti，BF16、FA2、4096、GQA-2，4 层、宽 512、2×2 梯度累积。A 为编译后普通 autograd，F 为相同整模型编译后显式 Graph，优化器在图外。保留正式训练默认路径。

**结论。原始 A/F 在第一次重放之前已出现不同的 embedding 参数梯度。** 本机单变量实验定位到两处反向路径：重复 token 的 embedding 梯度规约，以及 FA2 的非确定性反向。仅修其中一项仍有漂移；组合修复在本次 4096 配置下使 A/F 的 8 次更新、连续 F16 与两种 8+8 重启均逐位一致。恢复原始路径后第 9 次更新的 loss 仍相同，梯度已不同；同一磁盘 checkpoint 读回的模型、优化器、游标、token、RNG 和调度均对齐。没有观察到 Graph 残梯度或重复更新。此结论仅涵盖本次工作负载。

## 最早的差异与历史 0.0742

上轮原始 JSONL 的参数峰值为 **0.07421875**，第一次出现于索引 5（第 6 次更新）。旧 JSONL 将全部参数合并统计，未保存 argmax 名称、位置或训练中间张量；那一次运行的具体张量名 NOT_RUN，不能用新运行反推。

下表按各轮自己的 A8 对照，给出更新后全模型最大差、所属张量及扁平下标。相同初始化与种子仍可得到不同的误差轨迹。索引均从零开始。

|实验|更新次数|最大权重差|参数名|扁平下标|
|---|---|---|---|---|
|baseline|1|0|全部相同|—|
|baseline|2|5.088001e-05|transformer.h.3.attn.c_q.weight|198533|
|baseline|3|0.02734375|transformer.wte.weight|3035185|
|baseline|4|0.046875|transformer.wte.weight|3035185|
|baseline|5|0.05859375|transformer.wte.weight|3035185|
|baseline|6|0.05859375|transformer.wte.weight|3035185|
|baseline|7|0.05859375|transformer.wte.weight|3035185|
|baseline|8|0.05859375|transformer.wte.weight|3035185|
|resume|1|0|全部相同|—|
|resume|2|5.088001e-05|transformer.h.3.attn.c_q.weight|198533|
|resume|3|0.01953125|transformer.wte.weight|810415|
|resume|4|0.0390625|transformer.wte.weight|4043154|
|resume|5|0.0546875|transformer.wte.weight|4043154|
|resume|6|0.06420898|transformer.wte.weight|2742256|
|resume|7|0.07714844|transformer.wte.weight|2742256|
|resume|8|0.07800293|transformer.wte.weight|2742256|

## 单变量反向干预

embedding 实验保留原 forward，通过显式自定义算子调用 ATen embedding_dense_backward，阻止 Inductor 将重复 token 的梯度写入融合为原子 scatter。fa2 实验只传入 deterministic=True。both 同时应用两个开关，全部为审计子进程局部修改。

|实验|第1微步的不同参数梯度|第2更新首微步的不同参数梯度|8步最大参数差|最后一步最大梯度差|逐项完全相同的更新数|
|---|---|---|---|---|---|
|baseline|transformer.wte.weight|transformer.wte.weight, transformer.h.0.attn.c_q.weight, transformer.h.0.attn.c_k.weight, transformer.h.0.attn.c_v.weight, transformer.h.0.attn.c_proj.weight, transformer.h.1.attn.c_q.weight, transformer.h.2.attn.c_q.weight, transformer.h.3.attn.c_q.weight|0.05859375|0.0009799749|1/8|
|embedding|无|transformer.h.0.attn.c_q.weight, transformer.h.1.attn.c_q.weight, transformer.h.2.attn.c_q.weight, transformer.h.3.attn.c_q.weight|0.0859375|9.187311e-05|1/8|
|fa2|transformer.wte.weight|transformer.wte.weight|0.04882812|0.00097996|1/8|
|both|无|无|0|0|8/8|
|repeat|transformer.wte.weight|transformer.h.0.attn.c_q.weight, transformer.h.0.attn.c_k.weight, transformer.h.0.attn.c_v.weight, transformer.h.1.attn.c_q.weight, transformer.h.2.attn.c_q.weight, transformer.h.3.attn.c_q.weight|0.06933594|0.0009799749|1/8|

首个原始 microbatch 尚未 replay，只有 transformer.wte.weight 的梯度出现差异。在[同配置 Inductor 生成代码](../outputs/compile_cuda_graph_joint_audit/runs/F4096_inductor.log#L4603)中该参数按 token ID 执行 tl.atomic_add(..., sem='relaxed')。重复索引的加法顺序可变；仅切换 embedding 反向即消除此处差异。继续训练时只固定 embedding 仍会在 Q 投影等处出现差异；只固定 FA2 仍留下词嵌入差异。该实验把最早的差异定位到 embedding 权重反向的聚合；第二条路径定位到 FA2 反向选项，线程块内的首次不同指令 NOT_RUN。

## 每层、每项误差

每个已采样前向/反向张量的指标保存在 layers/F8_tensors.jsonl，kind=layer_micro0/1。包括每层输入、attention 输入归一化结果与输出、FFN 输入归一化结果与输出、block 输出及 embedding 输出，forward 与 adjoint 分列。独立探针将数值写入 GPU 静态缓冲，不作为原始无插桩 kernel 排序的证据。采样更新为第 1、2、8 次，两次 microbatch 各采一份。attention、FFN、embedding 的参数梯度及累积结果逐名保存在 baseline/F8_tensors.jsonl。RMSNorm 不带可学习权重，参数梯度 N/A；相邻输入/输出 adjoint 有实测。token ID 为整数，输入梯度指连续激活的导数。

每条记录含最大绝对误差 max、平均绝对误差 mean、相对 L2 rel_l2、不一致元素数 unequal、首个不同元素 first、最大差位置 argmax、元素总数 n 和 dtype。first 是按 contiguous 扁平顺序的下标。参考全零且实际非零时，rel_l2 为 null（数学上无有限相对误差）。梯度另含超过已有局部阈值的元素数 outside。

|更新、微步|观测张量数|前向最大差|输入或输出 adjoint 最大差|embedding 输出 adjoint 最大差|
|---|---|---|---|---|
|1，1|50|0|0|0|
|2，1|50|0|7.027801e-11|7.027801e-11|
|8，1|50|0.0752196|5.062918e-08|5.062918e-08|
|1，2|50|0|0|0|
|2，2|50|0|2.894351e-13|2.894351e-13|
|8，2|50|0.078125|5.215406e-08|5.040209e-08|

## 更新事务、数值传播与调度

同一运行逐次读取更新前参数及优化器状态、每个观测微步累积的 p.grad、有效目标缩放后的梯度、更新后参数及优化器状态。delta 是更新前后权重转换为 FP32 后的实差，不把 BF16 写回误差藏在参数范数内。AdamW 的 step、exp_avg、exp_avg_sq 及按组持有的 Muon momentum_buffer、second_momentum_buffer 独立比较。组别、实际 LR、WD、momentum/betas、全局范数与裁剪系数逐步留档。

|更新|有效目标数|loss A|loss F|最大梯度差|最大更新差|Adam 一阶、二阶最大差|Muon 两种状态最大差|裁剪系数 A、F|
|---|---|---|---|---|---|---|---|---|
|1|16338|9.011586|9.011586|3.72529e-09|0|2.328306e-10 / 8.673617e-19|0 / 0|0.1578917 / 0.1578917|
|2|16331|8.965437|8.965437|1.494936e-08|5.088001e-05|5.820766e-11 / 1.084202e-19|3.075229e-10 / 4.14133e-06|0.1374129 / 0.1374129|
|3|16343|8.870244|8.870244|3.059395e-05|0.02734375|8.08388e-07 / 4.11049e-10|3.774221e-08 / 3.111729e-05|0.1321155 / 0.1321155|
|4|16350|8.748788|8.748791|6.116368e-05|0.03125|1.255772e-06 / 9.101768e-10|7.323797e-08 / 8.317386e-05|0.1028691 / 0.1028699|
|5|16315|8.566776|8.566771|6.129406e-05|0.02734375|1.046457e-06 / 4.899334e-10|1.837325e-07 / 8.782966e-05|0.06461203 / 0.06461029|
|6|16297|8.440384|8.440523|0.0002454445|0.03515625|2.675224e-06 / 4.198682e-09|2.34606e-07 / 8.680311e-05|0.05246588 / 0.05247536|
|7|16322|8.255707|8.256046|0.0004901439|0.02148438|4.740083e-06 / 1.348144e-08|3.187561e-07 / 0.0002818846|0.03802379 / 0.03803563|
|8|16327|8.155245|8.155816|0.0009799749|0.01757812|8.929987e-06 / 3.435662e-08|5.262773e-07 / 0.0004240749|0.03186588 / 0.03187782|

完整复跑 resume/raw/*.bin 与 *_raw_index.jsonl 保存原始张量，索引顺序为 dtype、shape、字节偏移、字节数、SHA-256，相同内容只存一次。before、grad_normalized、opt_before、delta、after 与 opt_after 对应一次真实更新，grad_micro1 是两次 microbatch 累积后的梯度。原始 microbatch 梯度采样范围由 observed.py 指定。每步权重指纹与 loss 位于相应 *_steps.jsonl。

## 连续 16 步与分叉恢复

本节的三条路径共享 F 的第 8 步已提交 checkpoint：F16 连续完成 16 步；F_resume 在独立进程加载同一 checkpoint 后继续 8 步；off_resume 由相同文件启动，恢复后走编译非 Graph 路径。三者使用 16 步调度；未用单独的 8 步调度拼接。

|干预|恢复分支|比较步数|首步更新前权重、optimizer 与连续完全相同|token、游标与 RNG|各组调度|最大 loss 差|最大权重差|状态、梯度和权重全部逐位相同|
|---|---|---|---|---|---|---|---|---|
|resume|F_resume|8|True|True|True|2.649519e-05|0.06640625|False|
|resume|off_resume|8|True|True|True|3.878954e-05|0.05859375|False|
|both|F_resume|8|True|True|True|0|0|True|
|both|off_resume|8|True|True|True|0|0|True|

逐步恢复比较与指纹见 checkpoint_paths.csv。*_checkpoint.jsonl 在首次恢复更新开始前独立读取磁盘文件，比较权重、optimizer 张量及 group 元数据、CPU/GPU RNG 字节指纹，记录磁盘 loader 各字段和当前图是否已建立。全量 loader 包含进程本地计数，分别核对，不使用单一摘要替代数据顺序。

## Capture、replay 与显存

在显式 capture 上下文外、紧邻进入/退出分别取 CPU/CUDA RNG、全部参数、优化器、梯度的摘要。逐 microbatch 记录图输入与新 x、y 的内容摘要、静态指针、p.grad 绑定、清梯度后 grad 为 None、回退数；前反向前后另验参数和优化器未被更新。图不会序列化进 checkpoint。

|运行|实际捕获步（索引）|上下文前后 RNG、参数、optimizer、grad 完全相同|重放输入逐批与来源相同|梯度指针绑定|每次更新前模型与 optimizer 未提前修改|
|---|---|---|---|---|---|
|resume/F16|1|True|True|True|True|
|resume/F_resume|9|True|True|True|True|
|both/F16|1|True|True|True|True|
|both/F_resume|9|True|True|True|True|

|路径|活跃 allocated MiB|生命周期峰值 allocated MiB|峰值 reserved MiB|普通池 segment MiB|图私有池 segment MiB|inactive_split MiB|静态 x+y、loss、grad|
|---|---|---|---|---|---|---|---|
|A8|246.012|1190.500|1342.000|1342.000|0.000|431.988|N/A|
|F8|252.263|1196.251|1910.000|934.000|976.000|567.737|131072 B，4 B，66.000 MiB|

第 8 次更新结束时，F 私有池段 976 MiB、普通池 934 MiB；A 普通池 1342 MiB。**976 + (934 − 1342) = 568 MiB**。F 稳态活跃 allocated 仅多约 6.25 MiB。图私有池已释放到池内的块仍需为 replay 保持地址，inactive_split 与段容量有重叠，不能另外相加。静态梯度与绑定的 p.grad 指向同一存储，也不能二次计数。编译缓存单独占用的 GPU 字节、逐个临时张量与硬件碎片成本 NOT_RUN；按池逐阶段快照在 *_memory.jsonl。

## 验收边界

使用既有局部 Graph 测试的参数梯度容差 rtol=0.04、atol=0.0005 统计 outside；这些阈值原本用于局部配置，不扩大为正式 16 步训练标准。权重更新、checkpoint 及 RNG/数据使用原始差异或严格相等。对于缺乏既定全程容差的项目，只报告实测，不以临时阈值签署验收。初始审计因未导入 subprocess 在启动前退出；首次基线恢复遇到并发修改 nanochat/mx_quant.py 导致源码归档失败，保留日志，另开独立目录复跑。

[实验代码、原始记录及回归测试](../outputs/cuda_graph_training_correctness_audit/) · [训练循环](../scripts/base_train.py) · [梯度缓冲与重放](../nanochat/gpu_profiles/graph.py) · [AdamW 与 Muon 更新](../nanochat/optim.py)。

## 同一误差位置的传播

下表固定在原始张量复跑 resume/F8 的最大权重差坐标，从两份二进制归档回读该元素，避免把不同张量、不同位置的最大值误当成一条因果链。梯度为裁剪前有效目标缩放值，动量是本次裁剪和更新之后的值。
坐标为 transformer.wte.weight[flat=2742256]。A、F 元素按此顺序成对列出。

|更新|更新前权重|归一化梯度|Adam m|Adam v|写回增量|更新后权重|
|---|---|---|---|---|---|---|
|1|-0.001350403 / -0.001350403|0 / 0|0 / 0|0 / 0|0 / 0|-0.001350403 / -0.001350403|
|2|-0.001350403 / -0.001350403|0 / 0|0 / 0|0 / 0|0 / 0|-0.001350403 / -0.001350403|
|3|-0.001350403 / -0.001350403|0 / 0|0 / 0|0 / 0|0 / 0|-0.001350403 / -0.001350403|
|4|-0.001350403 / -0.001350403|0 / 0|0 / 0|0 / 0|0 / 0|-0.001350403 / -0.001350403|
|5|-0.001350403 / -0.001350403|8.440111e-09 / -2.80852e-09|1.091394e-10 / -3.637979e-11|1.488925e-21 / 1.654361e-22|-0.02477264 / 0.01563263|-0.02612305 / 0.01428223|
|6|-0.02612305 / 0.01428223|0 / 0|8.731149e-11 / -2.910383e-11|1.482308e-21 / 1.646089e-22|-0.01464844 / 0.009155273|-0.04077148 / 0.0234375|
|7|-0.04077148 / 0.0234375|0 / 0|7.003109e-11 / -2.33058e-11|1.47569e-21 / 1.637818e-22|-0.008056641 / 0.004882812|-0.04882812 / 0.02832031|
|8|-0.04882812 / 0.02832031|1.285225e-07 / 1.44355e-07|8.767529e-10 / 9.022187e-10|8.555033e-20 / 1.058791e-19|-0.01049805 / -0.009643555|-0.05932617 / 0.01867676|

在这次原始复跑的最大误差坐标，第 5 次更新前两侧权重相同；归一化梯度却分别为 +8.44×10⁻⁹ 和 −2.81×10⁻⁹。Adam 一阶动量随之异号，写回增量为 −0.02477 / +0.01563。第 6、7 次该坐标梯度为零，已有动量继续推动权重分离。这里可以直接看到小梯度差经自适应归一化、动量与 BF16 写回扩大的过程；其他坐标未必遵循相同轨迹。

逐标量 loss 的 max/MAE、相对误差、不等数量及首次不同位置另见 loss_metrics.csv。磁盘到实时加载在两条恢复分支上按 dtype、数值逐项检查；更新前全参数指纹与连续基线一致。动量和权重的数值差出现在第一次恢复更新的反向及随后的 optimizer.step。模型、优化器、scheduler、RNG、dataloader 序列化已用独立证据排查；关图仍有同类偏差。

## 修复方案与回归

实验性修复见 intervention.py。保留原词嵌入前向和参数布局，替换其反向聚合为独立 ATen CUDA 算子，避免生成 unordered atomic scatter；对 FA2 调用显式传 deterministic=True。两项都只在被审计的新子进程内启用。两种反向都与 Graph 外优化器兼容，未调整 BF16、LR、WD、裁剪或 scheduler。未改正式默认配置。

|组合修复验收|判据|实测|
|---|---|---|
|多步 loss|A/F 连续 8 步严格相等|True|
|梯度和参数更新|A/F 连续 8 步严格相等|True|
|优化器与调度|A/F 连续 8 步严格相等|True|
|RNG|A/F 连续 8 步严格相等|True|
|每层前向与输入导数|两组各6个已观测微步、50项逐位相同|True|

回归用例为 test_trajectory.py（从实际 GPU 产物核对完整训练和两种重启轨迹）及 test_static_embedding.py（新建真实 CUDA Graph、重复 token 求导、梯度累积/清零、重新捕获）。结果：7 passed in 6.30s。固定数据、单卡、4096、微批2和当前软件版本之外，均为 NOT_RUN。
