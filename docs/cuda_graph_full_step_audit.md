# Base 完整训练步 CUDA Graph 专项审计

**结论：保留现有正式训练默认值。完整 MuonAdamW 更新入图未获准入。** 既有 188,364 tokens/s 来自固定学习率 fused AdamW 实验。正式 Base 同时更新 AdamW 和 Muon 参数组，还需要在提交更新之前处理无效目标、梯度溢出和重试。两种实验的吞吐不可直接换算。

|完整步验收项|判定|依据|
|---|---|---|
|代码实现|未通过|直接捕获正式事务发生 CUDA 捕获异常；无可重放的正式 C|
|数值一致性|未验证|A/B 的逐步差异见下表；C 无成功更新轨迹|
|断点恢复|未验证（完整 C）|可检验从已提交 A/B checkpoint 重启；C 图运行中断后的恢复没有成功轨迹|
|性能收益|未验证（完整 C）|仅对完成的 A/B 训练计时；无正式 C 稳态窗口|
|成为默认路径|否|保留现有训练默认设置和历史 checkpoint|

正式 A、B 均完成 3 种 dtype × 4 个长度的 8 步对照。正式 C 的 12 个配置均在捕获阶段退出，未产生任何完整图重放吞吐。单独去掉数据和前反向后，正式优化器本身仍在梯度范数读回处阻塞捕获。

在 BF16 两轮短测中，B 对 A 的平均吞吐变化依次为 512 **+4.4%**、1024 **+3.6%**、2048 **−8.0%**、4096 **−14.0%**。512 的补跑有一次 CUDA unknown error，表格使用首轮成套成功的 AB/BA 对照。两轮各 5 个稳态更新不足以证明小幅收益可长期复现。

## 实验设置

WSL Linux，单卡 RTX 4060 Ti（SM 8.9），PyTorch 2.9.1+cu128、CUDA 12.8、flash-attn 2.8.3。使用正式 scripts/base_train.py 与真实 Base 数据，4 层、宽 512、8 个 Q 头、2 个 KV 头，词表 8192，microbatch 2、累积 2，每步输入 4 × 序列长度个 token。模型与数据种子均为 2026。每次 8 次更新，前 2 次学习率预热，使用 Base 调度、各组 WD 和 Muon momentum，裁剪上限 0.05，BF16/FP16 使用 FA2，FP32 请求 SDPA。预取和 projection/RMSNorm 单项编译关闭，以固定比较条件。A 使用正式非 Graph 分支，B 使用正式前反向 Graph 分支，两者沿用各自原有编译策略。C 从 A 的 step 4 分叉，先以原路径预热再尝试捕获；发生异常即终止子进程。C 未完成等长 A/B/C 比较。

## 实际训练性能

BF16，两轮按 AB、BA 交叉执行。每轮取 Base 日志的 Run steady-state throughput（预热 3 步后 5 步），平均两轮吞吐；对应步耗时按输入 token 数换算。阶段列为两轮稳态 CUDA Event 和数据获取时间的中位数，峰值取稳态记录最大值。B 的前反向在同一 replay 内，合并列出。数据获取可能与 GPU 工作重叠，阶段不可相加。测量钩子每步同步一次，两条路径使用相同钩子。

|长度|路径|两轮输入 tok·s⁻¹|步 ms|前向或 B 前反向 ms|反向 ms|更新阶段 ms|取数 ms|allocated、reserved MiB|
|---|---|---|---|---|---|---|---|---|
|512|A|59,451 / 60,844|34.05|5.95|9.30|11.94|4.03|382.4 / 478.0|
|512|B|62,189 / 63,431|32.61|14.53|—|12.56|14.01|375.2 / 622.0|
|1024|A|113,854 / 118,649|35.23|7.54|12.26|9.82|9.26|497.4 / 558.0|
|1024|B|116,919 / 123,857|34.02|21.37|—|9.69|20.92|375.8 / 820.0|
|2048|A|156,624 / 155,537|52.49|13.27|23.99|9.69|27.84|728.8 / 840.0|
|2048|B|145,278 / 141,876|57.06|42.79|—|10.03|42.16|377.6 / 1064.0|
|4096|A|167,581 / 171,900|96.52|28.41|54.39|9.84|71.05|1190.5 / 1342.0|
|4096|B|146,561 / 145,327|112.26|98.88|—|10.29|97.59|380.8 / 1712.0|

Kineto 单独运行，第 7 次更新的主机 launch API / 实际 GPU kernels / 设备活动区间占比：
- 512 A：737 / 741 / 48.6%。
- 512 B：263 / 1379 / 69.7%。

设备活动区间占比按 profiler 时间线求并集，不能代表硬件 SM 利用率。分长度补充采样与捕获计时见文末；独立 SM 利用率未验证。

## 逐步数值与数据核对

以每个已完成的 A/B 配对逐步比较。下表给出 8 步最大绝对差；原始记录另含每步相对 L2、不同张量数、每参数 step、各组调度和输入/目标摘要。输入摘要相同验证两条路径收到相同的 microbatch 序列，不能独立证明上游语料游标绝对正确。梯度取有效目标归一化和 FP16 unscale 之后、全局裁剪之前；实际参数增量由每个参数更新前后作差得到。Muon 动量按优化器实际保存的分组张量比较。未设新的宽松容差。

|dtype|长度|步数|输入、有效数、LR、WD、step 全同|最大 loss 差|梯度|实际更新|参数|Adam m、v|Muon m、v|
|---|---|---|---|---|---|---|---|---|---|
|bfloat16|512|8|True|0.00131|0.000884|0.0391|0.117|2.54e-05 / 5.99e-09|1.01e-06 / 0.000603|
|bfloat16|1024|8|True|0.000959|0.00151|0.0625|0.211|7.65e-05 / 1.79e-07|4.57e-06 / 0.00178|
|bfloat16|2048|8|True|0.0161|0.0453|0.0985|0.305|0.000698 / 2.2e-06|1.43e-05 / 0.000626|
|bfloat16|4096|8|True|0.121|0.721|0.117|0.473|0.00227 / 1.25e-05|1.09e-05 / 0.00187|
|float32|512|8|True|1.59e-05|2.8e-05|0.00181|0.00352|5.88e-07 / 3.13e-10|6.39e-08 / 1.49e-05|
|float32|1024|8|True|7.11e-05|0.000143|0.00749|0.0132|2.79e-06 / 5.7e-09|1.38e-07 / 6.56e-05|
|float32|2048|8|True|0.000428|0.00137|0.0112|0.0146|2e-05 / 6.16e-08|3.84e-07 / 5.25e-05|
|float32|4096|8|True|0.00263|0.0129|0.0313|0.0559|6.1e-05 / 2.71e-07|3.47e-07 / 0.000146|
|float16|512|8|True|0.00013|0.000291|0.0358|0.108|7.2e-06 / 3e-09|6.36e-07 / 0.000134|
|float16|1024|8|True|0.00197|0.00405|0.0508|0.156|8.23e-05 / 1.57e-07|3.77e-06 / 0.00199|
|float16|2048|8|True|0.00359|0.0124|0.0723|0.224|0.000138 / 3.97e-07|2.54e-06 / 0.000283|
|float16|4096|8|True|0.00183|0.00576|0.105|0.415|2.93e-05 / 1.71e-07|1.34e-06 / 0.000422|

初始化权重 SHA-256：float32/512=相同，float32/1024=相同，float32/2048=相同，float32/4096=相同，float16/512=相同，float16/1024=相同，float16/2048=相同，float16/4096=相同。未留初始摘要的 BF16 批次仅确认相同配置与种子。

在 BF16、4096 下，首步累计 replay 为 0，梯度相对 L2 已达 0.00699；第 8 步升至 1.29。差异在首次 replay 前已经出现，两条正式分支的编译与算子路径也不同。现有对照无法把全部误差归因于静态输入、重放或某个算子；长序列不宜据此认定训练等价。

## 断点、回退与环境异常

|dtype|512 实验|与各自连续运行比较的步数|所有已测张量逐位一致|输入与 RNG|调度、step、scaler|loss|step 8 成功发布|
|---|---|---|---|---|---|---|---|
|bfloat16|A512_resume|4|False|True|True|False|True|
|bfloat16|B512_resume|4|False|True|True|False|True|
|bfloat16|C512_fallback|4|False|True|True|False|True|
|float32|A512_resume|4|False|True|True|False|True|
|float32|B512_resume|4|True|True|True|True|True|
|float32|C512_fallback|4|False|True|True|False|True|
|float16|A512_resume|4|False|True|True|False|True|
|float16|B512_resume|4|False|True|True|False|True|
|float16|C512_fallback|4|False|True|True|False|True|

恢复使用独立临时目录。首轮复制源目录时也复制了已发布的 step 8，保护机制拒绝覆盖；此轮只可用于比较内存轨迹。重测仅复制 step 4。fallback 是独立进程从已提交 A4 重跑的验证，不构成 C 进程内任意异常自动回滚证明。各次恢复的源模型、优化器 shard 与 meta 文件 SHA-256 记录在对应的 _input_checkpoint.json。首轮 1024 的 B 进程出现 CUDA unknown error，已另建目录重试。

## 捕获边界与实施判断

- Base 每个更新窗口先清梯度并按 microbatch 求和，再读取设备端有效 target 数与 loss，按实际有效数缩放。将整个循环直接置于 capture 内会遇到主机读数与数据依赖分支。
- FP16 还需 unscale、检查 found_inf、降 scale、恢复 RNG 并重试同一窗口。实现完整图必须保证拒绝步的参数、动量、step 和数据游标均不提交。BF16 的结果不能替代这项验证。
- MuonAdamW 在更新前读取全局梯度范数，AdamW 分组含 Python step 计数；学习率、WD 和 Muon momentum 由 Python 按窗口写入。单独把 opt.step() 放进图无法证明这些值随 replay 更新。
- 正式 B 有独立的 x/y 缓冲，在 replay 前按当前 microbatch 复制，重新绑定或清零梯度存储。形状、divisor、文档策略或 packed offsets 容量改变会触发显式报错或 eager 分支。checkpoint 恢复后应重新构图；跨旧地址重放、故障期间部分更新和 FP16 强制溢出回退尚未通过正式验收。
- 当前安全恢复边界是已发布的完整 checkpoint。出现 CUDA 捕获错误后退出进程，从已提交模型、优化器、RNG 和数据状态恢复，不能在可能已部分更新的对象上重复执行 step。

正式 C 的直接捕获结果如下。每种配置列出首个具体错误，失败步不折算吞吐。

|dtype|长度|结果|
|---|---|---|
|bfloat16|512|RuntimeError: Base accumulation failed at step 6: rank 0: AcceleratorError: CUDA error: operation would make the legacy stream depend on a capturing blocking stream|
|bfloat16|1024|RuntimeError: Base accumulation failed at step 6: rank 0: AcceleratorError: CUDA error: operation would make the legacy stream depend on a capturing blocking stream|
|bfloat16|2048|RuntimeError: Base accumulation failed at step 6: rank 0: AcceleratorError: CUDA error: operation would make the legacy stream depend on a capturing blocking stream|
|bfloat16|4096|RuntimeError: Base accumulation failed at step 6: rank 0: AcceleratorError: CUDA error: operation would make the legacy stream depend on a capturing blocking stream|
|float32|512|RuntimeError: Base accumulation failed at step 6: rank 0: AcceleratorError: CUDA error: operation would make the legacy stream depend on a capturing blocking stream|
|float32|1024|RuntimeError: Base accumulation failed at step 6: rank 0: AcceleratorError: CUDA error: operation would make the legacy stream depend on a capturing blocking stream|
|float32|2048|RuntimeError: Base accumulation failed at step 6: rank 0: AcceleratorError: CUDA error: operation would make the legacy stream depend on a capturing blocking stream|
|float32|4096|RuntimeError: Base accumulation failed at step 6: rank 0: AcceleratorError: CUDA error: operation would make the legacy stream depend on a capturing blocking stream|
|float16|512|RuntimeError: Base accumulation failed at step 6: rank 0: AcceleratorError: CUDA error: operation would make the legacy stream depend on a capturing blocking stream|
|float16|1024|RuntimeError: Base accumulation failed at step 6: rank 0: AcceleratorError: CUDA error: operation would make the legacy stream depend on a capturing blocking stream|
|float16|2048|RuntimeError: Base accumulation failed at step 6: rank 0: AcceleratorError: CUDA error: operation would make the legacy stream depend on a capturing blocking stream|
|float16|4096|RuntimeError: Base accumulation failed at step 6: rank 0: AcceleratorError: CUDA error: operation would make the legacy stream depend on a capturing blocking stream|

## 复核入口

训练插桩、执行参数及逐步 JSONL 位于 [审计实验目录](../outputs/cuda_graph_full_step_audit/)。同一配置优先展示已完成的重测，否则展示首轮。完整误差轨迹见各 dtype 的 B&lt;长度&gt;.jsonl，性能见 perf0/1 日志。入口为 [driver.py](../outputs/cuda_graph_full_step_audit/driver.py)、[worker.py](../outputs/cuda_graph_full_step_audit/worker.py) 与 [hooks.py](../outputs/cuda_graph_full_step_audit/hooks.py)。代码边界见 [Base](../scripts/base_train.py)、[优化器](../nanochat/optim.py) 与 [前反向图](../nanochat/gpu_profiles/graph.py)。

## 补充测量

下表的首次 B 捕获时间为进入到退出显式 CUDA Graph capture 上下文的主机耗时，排除前三个预热 microbatch、输入克隆和第一次 replay。NVML 是单次设备采样，采样区间可能跨步；短测无法给出稳定训练的硬件利用率。分项事件取第 7 次更新最后一个 microbatch。

|长度|路径|捕获 ms（一次）|launch API|GPU kernel|设备忙 %|NVML GPU %|B 单 microbatch 前向、反向 ms|
|---|---|---|---|---|---|---|---|
|512|A|—|737|741|48.6|7|—|
|512|B|26.3|263|1379|69.7|29|2.05 / 4|
|1024|A|—|706|710|88.1|31|—|
|1024|B|21.2|232|1348|89.9|1|3.59 / 7.03|
|2048|A|—|737|741|82.3|45|—|
|2048|B|22.8|263|1419|91.8|53|7.26 / 14.2|
|4096|A|—|755|759|94.2|89|—|
|4096|B|31.2|263|1435|96.2|73|16.2 / 33.3|

独立 fused AdamW 小模型使用设备 LR、设备端预衰减、显式 step 和提交门控。该实验没有 Muon 分组或正式 GradScaler，不能替正式 C 签署验收。以下按成功轨迹汇总，每个精度和长度均要求取得 8 个 C 更新。

|dtype|长度|C 完成步|对 A 最大参数差|对 A 最大梯度差|C 恢复逐位相同|拒绝两类坏窗口后状态不变|
|---|---|---|---|---|---|---|
|bfloat16|1024|8|0.00195|4.44e-06|False|True|
|bfloat16|2048|8|0.00293|7.07e-06|False|True|
|bfloat16|4096|8|0.00293|4.41e-06|False|True|
|bfloat16|512|8|0.00293|6.27e-06|False|True|
|float16|1024|8|0.000324|6.92e-07|True|True|
|float16|2048|8|0.00038|8.84e-07|True|True|
|float16|4096|8|0.000334|6.21e-07|True|True|
|float16|512|8|0.000234|7.85e-07|True|True|
|float32|1024|8|7.15e-07|2.33e-10|True|True|
|float32|2048|8|9.54e-07|2.33e-10|True|True|
|float32|4096|8|7.15e-07|2.91e-10|True|True|
|float32|512|8|7.15e-07|2.91e-10|True|True|

- 实际 FP16 A 注入溢出，拒绝时参数和优化器状态摘要不变：True；重试的两组输入、目标摘要相同：True；scale 从 65536.0 变为 32768.0。
- 实际 FP16 B 注入溢出，拒绝时参数和优化器状态摘要不变：True；重试的两组输入、目标摘要相同：True；scale 从 65536.0 变为 32768.0。

## 故障隔离及复现

- 单独运行正式 MuonAdamW 的 AdamW 参数组并预热 3 次，随后只捕获 optimizer.step()。回溯是否命中全局梯度范数读回：True。独立回溯保存在 profiles/optimizer.json。
- 正式 GraphedTrainStep 类的小模型变长试验：7 次前向值与梯度核对，3 次 replay，1 次 eager fallback。变长 eager 步梯度 50.0000038，对应解析值 50，其他 6 步梯度与解析值相等；严格模式报错：--cuda-graph=on cannot replay this batch: shape, divisor, document policy or packed offset capacity changed。
- 实验命令在仓库根目录的 WSL Linux shell 执行。使用已有 CUDA 环境并为新运行指定唯一目录，以保留原始证据。

~~~bash
export PYTHONPATH=.:$HOME/.venvs/nanochat-fla-0.6.2 OMP_NUM_THREADS=4 RAYON_NUM_THREADS=4
export AUDIT_SERIES=verify_$(date +%s)
D=outputs/cuda_graph_full_step_audit
for dtype in bfloat16 float32 float16; do
  "$HOME/.venvs/nanochat-fa2-cu128/bin/python" "$D/driver.py" --dtype "$dtype"
done
~~~
