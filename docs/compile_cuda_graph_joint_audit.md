# torch.compile 与显式 CUDA Graph 联合优化审计

**范围。** WSL Linux，RTX 4060 Ti，PyTorch 2.9.1+cu128，GQA-2、FA2、BF16；4 层、宽 512、8 Q/2 KV、词表 8192。每个 microbatch 2 条序列，累积 2 次，8 个 optimizer updates，真实 Base 数据、相同初始种子和调度。数据预取、单项 projection/RMSNorm 编译均关闭，使用 Base 原有 fused CE、裁剪和 MuonAdamW。测试没有改变模型结构或 DSA 算法。其他设备、精度、架构、文档打包与长期收敛均为 NOT_RUN。

## 源码与执行边界

- [Base 参数](../scripts/training_cli.py#L191) 提供显式选择 --compile-graph-model。[模型与路径选择](../scripts/base_train.py#L852) 保留原模型用于优化器、checkpoint 与评估。A 在 graph_blocker 存在时进行整模型静态编译；B 跳过整模型编译；诊断 E 使用 B 的原生算子和普通 autograd；F 编译同一模型，并将 OptimizedModule 交给 GraphedTrainStep。F 的编译选项 triton.cudagraphs=False，外层拥有唯一捕获；若 Graph 不可用，显式 F 报错。F 的两种长度都在第 1 个 update 后维持 10 个 Dynamo 图不再增长，graph_break 计数为 0，AOTAutograd 报告 10 个成功，F 的 profiler 也实际包含编译的 MLP 和 RMSNorm kernel。FA2 与 cuBLAS 作为外部 CUDA 算子执行属于编译路径的一部分。B/E 仍可使用已编译的局部优化器函数，故两者的编译计数并非零。
- [训练循环](../scripts/base_train.py#L1770) 调用模型或 graph_step。[显式微步](../nanochat/gpu_profiles/graph.py#L44) 运行 model(x,y)、loss/divisor、backward，先侧流预热 3 个 microbatch，然后捕获一次并 replay。每次 replay 前复制输入并绑定梯度，返回 loss 副本。数据统计、学习率、裁剪与 optimizer.step 在图外。
- [GPT.forward](../nanochat/gpt.py#L518) 经 embedding、[Block](../nanochat/gpt.py#L108)、[Q/K RMSNorm](../nanochat/attention_common.py#L109)、FA2 和 [MLP.relu²](../nanochat/gpt.py#L82)，进入 [训练 loss](../nanochat/gpt.py#L744)。反向由 autograd 或编译的 AOTAutograd backward 执行。运行时 kernel 与编译器生成代码用于交叉验证，不能仅凭编译包装类型判断。

## 完整训练性能

每个配置独立进程，轮内 ABEF / FEBA / EBFA 三种执行顺序；每轮排除前 3 个 update，统计后 5 步。三轮 tok/s 分别取独立 wall.py 运行的 Base 稳态日志，在 t0 前和 dt 前都显式同步 GPU，不安装观测钩子；步耗时按三轮合计输入量 / 合计时间换算。总前反向与优化器为 15 个稳定步的 CUDA Event 中位数。A/E 的前、反向分列来自稳定步；B/F 的分列来自单独 profiler 运行第 7 个 update，对两个 microbatch 分别记录外部事件后相加，不能与性能轮中位数直接相加。峰值是稳态 allocated/reserved 最大值。墙钟包含实际训练与两端同步，排除 checkpoint 发布、冷启动与 profiler。

|长度|模式|三轮输入 tok·s⁻¹|整步 ms|前向 ms|反向 ms|前反向 ms|优化器阶段 ms|allocated MiB|reserved MiB|
|---|---|---|---|---|---|---|---|---|---|
|2048|A|100297 · 150955 · 156459|62.77|13.44|25.26|39.00|9.59|728.82|840.00|
|2048|B|157950 · 140095 · 145524|55.54|14.47|29.29|43.02|10.08|377.64|1064.00|
|2048|E|132458 · 144596 · 129312|60.62|16.55|29.48|46.84|10.36|749.95|874.00|
|2048|F|157598 · 159420 · 166910|50.82|12.13|26.46|36.93|10.10|377.64|1168.00|
|4096|A|171561 · 151658 · 170378|99.90|29.09|56.28|85.24|10.15|1190.50|1342.00|
|4096|B|147498 · 147215 · 143251|112.25|33.21|68.61|101.37|10.20|380.76|1712.00|
|4096|E|142097 · 144980 · 121163|121.18|34.97|69.14|104.29|10.20|1232.52|1386.00|
|4096|F|175162 · 174739 · 169652|94.62|28.20|56.91|85.93|10.10|380.76|1910.00|

**配对设备耗时。** 同一 GPU 进程、参数、输入，各清梯度并累积两次相同输入的前反向。四条路径预热后轮换所有 24 个顺序。差值先在轮内相减，再取中位数；正的 A−F 表示在保留编译的条件下 replay 有净收益。此表不含数据与优化器。

|长度|A ms|B ms|E ms|F ms|A−F ms|B−F ms|F 快于 A 的轮数|
|---|---|---|---|---|---|---|---|
|2048|37.83|45.04|46.12|38.07|-0.06|6.59|10/24|
|4096|84.88|101.74|102.31|84.66|0.21|17.19|17/24|

完整步还记录了含 CUDA Event 插桩的独立三轮数据，见 *_r0/1/2.log 和 JSONL；上表的墙钟仅取 *_wall0/1/2.log。每一个 profiler、正确性检查和配对微基准均与墙钟运行分开。

## 实际捕获、编译与生命周期

Dynamo _compile.compile_inner 为该进程各次编译记录耗时之和，包含局部优化器、缓存命中与加载；干净缓存从源码编译耗时 UNKNOWN。Graph 时间为显式 capture 上下文进入至退出的主机耗时，排除输入克隆、预热及首个 replay。unique_graphs 与 graph_break 为整个进程的 Dynamo 计数，不应将每个编译图解释为一次 graph break。

|长度|模式|模型类型|Dynamo graphs、breaks|编译累计 s|显式 capture ms|捕获数、replay、fallback|固定 x、y、loss、grad 地址|replay 内 allocator 新分配|
|---|---|---|---|---|---|---|---|---|
|2048|A|OptimizedModule|10 / 0|5.42|N/A|0 / 0 / 0|N/A|N/A|
|2048|B|GPT|9 / 0|1.26|33.03|1 / 13 / 0|是|0|
|2048|E|GPT|9 / 0|1.36|N/A|0 / 0 / 0|N/A|N/A|
|2048|F|OptimizedModule|10 / 0|5.11|23.01|1 / 13 / 0|是|0|
|4096|A|OptimizedModule|10 / 0|4.58|N/A|0 / 0 / 0|N/A|N/A|
|4096|B|GPT|9 / 0|1.22|34.90|1 / 13 / 0|是|0|
|4096|E|GPT|9 / 0|1.30|N/A|0 / 0 / 0|N/A|N/A|
|4096|F|OptimizedModule|10 / 0|5.05|28.64|1 / 13 / 0|是|0|

allocator 指标仅测 Python CUDAGraph.replay() 两侧 PyTorch 分配计数的增量。外层明确存在静态输入复制和输出 clone；图私有池保留空间。其他库直接分配与硬件级内存流量 UNKNOWN。

## 4096 逐元素与归一化

数据来自独立 Kineto 的第 7 个完整更新。下表 add/mul/pow 为名称可识别的**独立 ATen** kernel 次数，不含已融合操作。RMS 前反向按 native layer_norm 的 RMS 模板、Triton 的 mean/pow/rsqrt 组合或 rms_norm 标记，计含该操作的 kernel，不等于数学操作次数。类型转换按名字可识别的 to_copy / cast 计数，无法由名字发现所有寄存器内转换。

|模式|GPU kernel 数|主机 launch|独立 add、mul、pow|RMS 前向、反向|可识别 cast|ATen 逐元素+Norm+Triton ms|FA2 ms|GEMM ms|Memcpy ms|
|---|---|---|---|---|---|---|---|---|---|
|A|757|753|35 / 46 / 1|36 / 54|205|20.36|25.09|37.99|0.03|
|B|1435|263|234 / 288 / 9|36 / 36|39|36.53|25.23|37.11|2.13|
|E|1347|1343|203 / 288 / 9|36 / 36|39|36.06|25.45|37.73|2.06|
|F|819|263|66 / 46 / 1|36 / 54|205|21.69|25.37|38.34|0.04|

本模型的 RMSNorm 调用 F.rms_norm(x, shape) 不带可学习 gamma，因此本路径没有 RMSNorm 权重梯度。以 r=(mean(x²)+eps)^(-1/2) 为例，y=xr，输入梯度 dx=r·dy−x·r³·mean(dy·x)。最后维度的平方和、归约与 rsqrt 生成行尺度；反向需要沿同一维度归约 dy·x，再做逐元素缩放与减法。若有 gamma，还需乘 gamma 并对样本维归约 dy·x·r；该变体 NOT_RUN。Inductor 可融合归约邻接的加乘、cast 和读写，跨行或跨 block 的归约不保证只用一个 kernel。ReLU² 的反向涉及阈值、上游梯度与 2·ReLU(x)。没有修改 RMSNorm 实现或手写 Triton。

**生成代码复核。** 在 [F4096 的 Inductor 输出](../outputs/compile_cuda_graph_joint_audit/runs/F4096_inductor.log) 第 94–106 行，embedding 取数提升到 FP32 后在寄存器中平方，按 512 维求和、除以 512、加 FP32 epsilon 并取 rsqrt。该 kernel 仍写出激活和行尺度，后续 kernel 可再次读取，不能宣称全模型只读一次。第 2696 行起的 MLP 反向把原激活和上游梯度各 load 一次，FP32 内算 max(0,x)、2·ReLU(x)、乘法和阈值选择，最后一次 store；中间结果不需经过单独的 GPU kernel 写回。第 3606 行起可见 RMSNorm backward 的多输入、归约和多个输出。融合改变了中间值的物化、舍入边界与归约分组，数学表达式相同；逐 bit 运算顺序一致未验证。没有硬件计数器证据给出全模型 DRAM 重读字节数（UNKNOWN）。

两个长度全步 launch/kernel 数补表（Kineto 记录的主机 API 与设备 kernel 分开计数）：

|长度|配置|主机 launch|GPU kernel|
|---|---|---|---|
|2048|A|737|741|
|2048|B|263|1419|
|2048|E|1327|1331|
|2048|F|263|803|
|4096|A|753|757|
|4096|B|263|1435|
|4096|E|1343|1347|
|4096|F|263|819|

## 训练数值与恢复

同一 tokenizer、初始化、数据流和调度，每步保存全部参数的裁剪前梯度、实际参数增量、参数、两阶 Adam 动量与两种 Muon 状态；下列均为跨步逐元素最大绝对差，相对 L2 及不一致张量数保存在 JSONL。未新增容差；非零误差不能宣称数值等价。

|长度|对 A|步数|初始权重、tokens、step、LR、WD 同|loss|参数梯度|参数增量|权重|Adam m、v|Muon m、v|
|---|---|---|---|---|---|---|---|---|---|
|2048|B|8|True|0.0163|0.0458|0.0985|0.305|0.000698 / 2.2e-06|1.44e-05 / 0.000651|
|2048|E|8|True|0.0163|0.0458|0.0985|0.305|0.000698 / 2.2e-06|1.43e-05 / 0.000645|
|2048|F|8|True|2.94e-05|0.000123|0.0273|0.0605|1.41e-06 / 7.58e-10|2.36e-07 / 7.37e-05|
|4096|B|8|True|0.12|0.718|0.117|0.473|0.00225 / 1.24e-05|1.09e-05 / 0.0019|
|4096|E|8|True|0.121|0.72|0.117|0.473|0.00225 / 1.24e-05|1.09e-05 / 0.00189|
|4096|F|8|True|0.000612|0.00098|0.0391|0.0742|8.56e-06 / 4.11e-08|4.4e-07 / 0.000324|

**恢复。** 每组从自己的 step 4 模型、optimizer 与数据状态在独立目录重启，重新编译或构图，并与同配置连续运行的 4 个后续更新比较。

|长度|配置|完成并发布 step 8|数据、CPU+CUDA RNG、step、LR、WD 相同|最大 loss 差|最大参数差|所有已测张量逐位相同|
|---|---|---|---|---|---|---|
|2048|A|True|True|5.77e-06|0.0156|False|
|2048|B|True|True|1.2e-05|0.0195|False|
|2048|E|True|True|1.73e-05|0.0166|False|
|2048|F|True|True|5.76e-06|0.0161|False|
|4096|A|True|True|0.000134|0.0391|False|
|4096|B|True|True|0.000222|0.043|False|
|4096|E|True|True|0.00022|0.0474|False|
|4096|F|True|True|7.56e-05|0.0234|False|

**单独的全 logits 与输入梯度检验。** 使用同一 A 训练到第 4 步的模型权重，向 embedding 输出加入值为零的可微扰动；完整 logits 比较以 A 为参照，梯度为真实输入 token 对应的平均 logit 对该扰动的导数。使用原输入和序列翻转输入各一次，报告两批最大绝对差。token ID 本身是整数。该 probe 的反向目标与正式 CE 不同，正式 CE 另有上述 8 步验证。

|长度|模式|全 logits 最大差|输入梯度最大差|输入梯度相对 L2 最大值|
|---|---|---|---|---|
|2048|A|0|0|0|
|2048|B|0.0103|7.45e-08|0.00884|
|2048|E|0.0103|7.45e-08|0.00884|
|2048|F|0|7.45e-09|1.02e-05|
|4096|A|0|0|0|
|4096|B|0.0153|5.96e-08|0.00852|
|4096|E|0.0153|5.96e-08|0.00852|
|4096|F|0|1.49e-08|0.000122|

## 证据与复现

完整日志、按名称的 GPU kernel 次数与时间、Kineto Chrome traces、逐步比较和失败运行记录见[实验目录](../outputs/compile_cuda_graph_joint_audit/)。主入口 run.py 复用上一轮审计的 Base 观测钩子；用 JOINT_OUT 指向新的目录。paired.py、activation.py 为独立诊断。[正式路径](../scripts/base_train.py) 可显式使用 --cuda-graph=on --compile-graph-model。首次接线测试发现新参数误加到 SFT parser，Baseline 启动时 AttributeError；已移回 Base parser，原日志保留。

## 判定与默认配置建议

**F 执行机制通过。** 两个长度均完成 8 步，捕获数 1、replay 13、fallback 0。4096 的显式 replay 将主机 launch 从 A 的 753 降到 F 的 263；F 有 819 个 GPU kernel，A 为 757、B 为 1435。逐元素/归一化/Triton 时间 A/B/F 为 20.36/36.53/21.69 ms。F 确实同时运行了 Inductor 融合和显式 Graph。

**增量收益分开判定。** 同进程 24 轮，2048 下 F 对 B 快 6.59 ms，但对 A 慢 0.06 ms；4096 下 F 对 B 快 17.19 ms，对 A 快 0.21 ms（17/24 轮领先）。F 的主要收益来自恢复整模型融合；减少 launch 的收益没有线性转化为前反向时间。
- 2048 双端同步整步吞吐：F 161,210 tok/s，相对 A +23.52%，相对 B +9.31%。
- 4096 双端同步整步吞吐：F 173,148 tok/s，相对 A +5.57%，相对 B +18.63%。

2048 的 A 第一轮仅 100,297 tok/s，后两轮为 150,955、156,459 tok/s。三轮汇总保留第一轮，不剔除慢样本；不能把相对 A 的整步百分比全部解释为 replay 的因果收益。工作负载不含预取，首轮波动根因 UNKNOWN。

**正式默认值建议：维持现状，F 保持显式实验选项。** F 可以读写 checkpoint 并恢复数据与步数；其恢复后权重与连续训练有差异，A 自身也有恢复漂移。F 对 A 的 4096 最大参数差 0.0742，不能因 loss 接近而宣布训练等价。F 的 4096 稳态峰值 reserved 为 1910 MiB，高于 A 的 1342 MiB。三轮短跑不能证明长期质量或普适的额外加速。

独立激活诊断的两次失败也保留在 runs/activation*.log 和 runs/embedding_probe*.log：直接 deepcopy 遇到不可序列化的 backend module，随后原模型默认流预热、侧流捕获造成隐式流依赖。最后复用 backend module 引用，复制模型，并让预热与捕获共享专用流；成功结果在 runs/activation{2048,4096}.json。这些探针故障与正式 F 路径分开记录。

复现时在仓库根目录使用 WSL 的 nanochat-fa2-cu128 环境，将 PYTHONPATH 设为仓库根与已安装的 FLA 路径，OMP_NUM_THREADS=4、RAYON_NUM_THREADS=4。依次执行输出目录中的 run.py、paired.py、activation.py、wall.py 和 report.py。实测结果保存在 runs/，复现应使用独立工作区或空输出目录；runner 拒绝覆盖现有日志。
