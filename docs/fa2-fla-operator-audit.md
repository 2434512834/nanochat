# FA2 / FLA 算子审计

## 修改前基线与验收计划

基线 c025327。未提交改动、旧诊断源码和校验值冻结于 `outputs/fa2_fla_operator_audit/`。沿 BASE → GPT → 注意力 → CE → 双微批归一化 → 裁剪 → AdamW 检查。优先隔离 FLA 块内三角求解和反向读出，另外用独立显式因果注意力验证 FA2。已有证据指向计算精度、归一化契约及验收形状检查三个不同风险。先测试比较器对形状、缺失记录、非有限数的处理，再以 FP64、有限差分、GPU 前反向和已有 BASE 恢复用例交叉验证。生产默认值和正式发布门禁沿用基线。

## 环境与基线

WSL Linux、RTX 4060 Ti 16 GB，驱动 621.47。实际加载 Python 3.12.3、torch 2.9.1+cu128、CUDA 12.8、Triton 3.5.1、flash_attn 2.8.3、FLA 0.6.2。torch matmul TF32 关闭。路径、autocast 与两项 Triton 环境配置见 [环境及分段数据](../outputs/fa2_fla_operator_audit/staged-telemetry.json)。旧真实门禁 seed 217，双微批监督目标 512/495，FP32 master 参数、BF16 计算，每组学习率、epsilon、衰减、裁剪和动量随超差坐标归档。dense 探针 seed 531，KDA 211，故障注入 217。局部梯度用同一外部随机张量驱动。各子实验独立进程启动，精度开关只在各进程内设定。

输入冻结检查包含相同量化输入、相同上游梯度、逐参数初值相等、同一有效 token 数和裁剪顺序。真实门禁克隆可复用的数据缓冲区，参数梯度名字集合必须一致。逐层 Eager 对照核验每次调用形状；Graph 回放的逐层钩子不可等价观测，仍以实际梯度、状态、损失验证。连续布局、转置布局、缺失梯度、非有限值、同元素数的不同形状分别检查。旧算子检查与发布权重检查保持独立。历史数据未被覆盖。

## FA2 与独立数学参考

`scripts/audit_dense_oracle.py` 显式进行 QK 点积、按头维开方缩放、因果及滑窗 mask、softmax 和 V 读出，FP64 路径不调用 SDPA。短输入全查，超过 129 时选取前端、31/32、中部及末尾查询；反向保留这些查询对全部 K/V 的依赖。使用量化前、量化后 FP64 及末端舍入三个对照。CPU gradcheck 验证参考梯度。

15 个长度从 31 至 12,288，交替使用 MHA/GQA/MQA、1/2/4 Batch 和 32/64/96 头维，各测全窗和左侧 31 窗口。这是覆盖矩阵，并非所有轴的笛卡尔积。独立 FP32 与 Math FP32 在 30 例的 dQ 均零超差。FA2 的 30 例前向全部通过；dQ 合计 1,441 个元素超差，最大相对 L2 为 0.394%。强制 Torch Flash 在支持的 15 个全窗用例也有 689 个 dQ 超差。Math BF16 的 dQ 均通过。SDPA Flash 在该 API 下不能显式传滑窗，标为 UNSUPPORTED。两个融合实现的相近误差不能证明具体某条第三方指令有错。见 [dense 原始结果](../outputs/fa2_fla_operator_audit/dense-all.jsonl)。

模型旧切点显示第 0 层投影与 Embedding 一致，输出投影前首次观察到差异。本轮将分歧进一步缩小到给定 Q/K/V 的 attention 调用。真实 packed FA2 在 31+34 长度、三种 KV 比例、半头及全头 RoPE、重置 RNG 的 dropout 下做了独立文档对照。6 个用例前向均通过，尾文档损失对前文档的 Q/K/V 梯度均为零，同种子 dropout 输出一致。此处的数学参考共享已旋转输入；RoPE 的独立公式另由已有回归覆盖。[打包原始结果](../outputs/fa2_fla_operator_audit/packed.jsonl)

对 65 和 513 Token 单独重建 Softmax 反向。以 FP64 算术、仅在叶子舍入为基线，再只将减项 `sum(dO × O)` 中的 O 换成实际 FA2 的保存输出，重建 dQ 与 FA2 的超差坐标在两种长度均由 46 降至 2。只将 dV 分支的概率舍入 BF16，65 Token 的 dV 与 FA2 逐位一致，513 Token 的相对 L2 降至 4.78e−5。这是对浮点执行顺序的独立实验证据，不能将剩余误差判为已修复。[一次一变量的反向消融](../outputs/fa2_fla_operator_audit/fa2-backward.jsonl)

## FLA 短卷积与 Q/K

短卷积独立公式按 4 个时间抽头相乘求和，另与 grouped Conv1d、项目 causal_depthwise 和实际 FLA causal_conv1d 比较。长度 3/4/5/31/32/33/64/65；非零初态、最终状态、SiLU、bias、输入/权重/bias/状态梯度均记录。FLA FP32 全部通过。FLA BF16 前向和最终状态通过，dx 有 9 个、dw 有 3 个超差；项目 BF16 基线相应为 157 和 25。两文档打包时，与下一文档无关的 dx 为零。证据支持存在舍入差异，未发现 padding 或抽头顺序颠倒。[卷积及归一化原始数据](../outputs/fa2_fla_operator_audit/frontend.jsonl)

在 FLA 0.6.2 的 `fla/modules/causal_conv1d/ops.py`，反向重调 `causal_conv1d_fwd(activation=None)` 取得 SiLU 预激活。内核用 FP32 累加但通过 `empty_like(x)` 把结果保存为 BF16，反向求导时已丢失低位。针对 CUDA BF16 的候选补丁只将该次重算的目标缓冲设为 FP32。相同 8 个长度的 dx/dw 超差由 9/3 降到 0/0，全部 16 组 FP32/BF16 通过输出、最终状态及四类导数的原阈值检查。真实双微批结果仍未放行。补丁以独立 FLA 源码副本加载，不需修改现有安装。[可版本化补丁](../outputs/fa2_fla_operator_audit/fla-conv-silu.patch) · [严格回归](../outputs/fa2_fla_operator_audit/verify-conv-patch.py) · [算子与更新证据](../outputs/fa2_fla_operator_audit/conv-recheck/conv-candidate/)

Scan 按 norm 下限归一化，FLA 按分母内加 epsilon 归一化，两者分别对照各自独立 FP64 公式。FLA 的 `fla/modules/norm/l2norm.py:104–107,173` 用保存的 y 和 rstd 计算反向投影项。改变保存 y 的精度，保留原公式、epsilon 和 BF16 输出，观察 7 类输入 × 3 头维。对照含零、极小、常规、大值、单维、稀疏和高度相关输入。同轮 FLA BF16 从 11 个梯度元素超差变为 0，FP32 两臂均为 0。一组单独 GPU 回归确认候选前向与原融合输出逐位一致。该候选在 packed 真实模型上将 Embedding 970 个超差变为 980，LM Head 5,574 变为 5,540，未通过发布门禁。[候选证据](../outputs/fa2_fla_operator_audit/norm-candidate/)

## KDA 首个异常中间量与反向

用独立 FP64 逐 Token Scan 按先衰减、再计算残差、按 beta 写入状态、最后读出构造参考。CPU 有限差分覆盖 q/k/v/log-decay/beta/初态。生产内核的 g 输入是 log-decay；此层无另一个独立的可微 decay 输入。门控投影的参数梯度属于完整模型检查。逐一施加输出损失、状态损失、两者之和，输出种子屏蔽前半段以检验跨块信号。两头分别慢、快衰减。两种 Chunk 对 15 个边界长度分别执行，共 30 个组合、90 组 VJP。保存区的三角矩阵只比较语义有效的下三角。

在 31 Token BF16 样本中，首块累计门 g、Aqk、逆三角矩阵 Akk 和 w 均在诊断阈值内，**首个测到超差的量是 WY 变换的 u**。FLA 的 `fla/ops/kda/chunk_fwd_wy.py:128–129` 等路径计算 `u = A @ (beta * V)`，先把右操作数写回输入 dtype。两种块宽各有 2 个 u 元素超差。首块 dQ 分别在慢/快头出现 8/0 个超差。65 Token 的首块 u 为 2/4 个超差；后续块存储的进入状态已有误差。513 Token 时，32 和 64 的 dK 慢/快头超差分别为 538/2 和 576/1。坐标数随形状和有效梯度规模改变，不等同于相对误差必定单调增长。每头分位数、相对范数、余弦及中间缓存见[逐块数据](../outputs/fa2_fla_operator_audit/state/kda.jsonl)。

在 65 Token 的相同保存因子上，重建生产 u 与实际 u 逐位一致。只消除 beta×V 的提前舍入，首块超差从 2/4 降至 0/2；只消除最终写回舍入，则为 2/3。只替换逆三角矩阵为精确逆，仍有 2/5。以两次 BF16 乘法、FP32 累加补偿 beta×V 低位，得到 0/2。将补偿 u 接入只在测试进程生效的 FLA 已保存状态路径，8 个训练形状的 dQ 合计从 763 降至 727，dK 从 1,431 降至 1,329。可确认 u 的贡献，不能将全部反向误差归入 u。额外一次矩乘及临时张量使候选存在开销，未做吞吐排名，也未部署。[逐项舍入](../outputs/fa2_fla_operator_audit/wy-candidate.jsonl) · [训练路径替换](../outputs/fa2_fla_operator_audit/wy-training.jsonl)

另外直接调用首个融合反向阶段 `chunk_kda_bwd_dhu_dv`，把其自身保存的 Aqk、w、qg、kg、g 输入提升为 FP64，按块反向计算 du、出口状态伴随量与初态梯度。65 Token 三种目标下，两种块宽的这些输出均未越过原梯度阈值。此检查把输入误差与该段局部算术分离；它无法证明之后的 dAkk、dqkg 和 intra 归约全部正确。[反向隔离](../outputs/fa2_fla_operator_audit/adjoint.jsonl)

FP32 控制进程仅变更一个环境量。65 Token 联合损失下，默认 Chunk 32/64 最大梯度相对 L2 为 0.00172/0.00173。仅切三角求解到 IEEE 为 0.00170/0.00168；仅切 Triton 默认 FP32 点积到 IEEE 为 0.000171/0.000297。两项开关各有独立样本，与上轮同时开启的样本分开保存。FP32 输入可能改变 FLA 的融合分支，不能将跨 dtype 的全部变化归于存储类型。[默认](../outputs/fa2_fla_operator_audit/default/kda.jsonl) · [仅三角求解](../outputs/fa2_fla_operator_audit/tril/kda.jsonl) · [仅点积](../outputs/fa2_fla_operator_audit/dot/kda.jsonl)

## 后段反向与状态精度对照

对另外两个实际执行的反向内核，使用相同的已保存输入，逐块构造独立 FP64 局部导数。33、65、129 Token、两种块宽、三种损失共 18 组，后段 intra 的 dq、dk、db、dg 全部在梯度阈值内。前一段 WY 的 dAkk 有 26 个超差，dk 有 2 个，db 有 1 个。仅在独立公式中把投影后的伴随量舍入 BF16，再与实际 dAkk 比较，26 个超差降到 0。写入位置为 FLA 0.6.2 的 `fla/ops/kda/chunk_bwd_wy.py`，在 `b_dvb.to(b_v_new.dtype)` 后计算 dA。在实际反向里用额外一次 BF16 矩阵乘法补回该项低位，六组联合损失的 dK 超差从 315 降到 297，dGate 从 273 降到 258，dBeta 从 23 升到 25。真实双微批有 12 次调用进入候选，Embedding 超差从 970 升到 999，LM Head 保持 5,574。[分段及舍入](../outputs/fa2_fla_operator_audit/backward-rounding.jsonl) · [反向补偿](../outputs/fa2_fla_operator_audit/backward-candidate.jsonl) · [真实模型](../outputs/fa2_fla_operator_audit/dakk-candidate/updates.jsonl)

仅将保存的块入口状态缓冲从 BF16 改为 FP32 时，65 Token 两种块宽的联合损失 dq、dk、dGate 超差数均相同。129 Token 时 dGate 在 Chunk 32/64 分别从 110/115 降至 95/109，dK 从 110/126 变为 110/127。块入口缓冲字节数精确翻倍。运行使用同一组 BF16 输入、相同 FLA 内核入口和保存状态模式，最终状态沿用 FP32。[状态精度逐例结果](../outputs/fa2_fla_operator_audit/state-storage.jsonl)

短卷积另以窗口 2、3、4 测量窗口长前后及 65 Token，含非零初态和 2 个 Batch。24 组 FP32/BF16 实际 prefill 及逐 Token update 均通过 FP64 输出检查，两种路径的最终缓存均与参考逐位一致。[逐 Token 卷积证据](../outputs/fa2_fla_operator_audit/conv-decode.jsonl)

## 更新坐标和性能

真实打包双微批按 1,007 个有效目标归一化。首轮正式入口得到 FA2 334/2,103、FLA 970/5,574 个 Embedding/LM Head 超差坐标。加强 logits 和 loss 有限性检查后，正式复测分别为 332/2,103 和 970/5,574。另一次保存所有坐标的诊断执行得到 FA2 337/2,103，FLA 970/5,574。FA2 的 Embedding 计数存在运行间差异，来源尚未确认。诊断轮 Embedding 超差全部位于使用过的输入行。Embedding 更新误差相对参考更新范数为 5.34% / 11.47%，LM Head 为 3.42% / 5.66%。*.pt 文件逐坐标保存双方原始梯度、两阶动量、初始值、裁剪、epsilon、解耦衰减、自适应项、实际与独立复算更新。[模块统计](../outputs/fa2_fla_operator_audit/updates.jsonl) · [有限性修复后正式入口](../outputs/fa2_fla_operator_audit/finite-checks/)

4K 诊断显式把 pinned host 输入复制到固定 CUDA 缓冲区，完整记录 30 步，另一次单步 capture 记录 kernel 名称；Profiler 未混入统计。两次 staged 运行超过 100 ms 的步数分别为 6 和 0。后一轮墙钟 P50/P95/P99 为 75.14/77.84/77.98 ms，均值 75.08 ms、标准差 1.61 ms、CV 2.15%，54,559 有效 Token/s。最长一步中 H2D 为 0.0073 ms，Forward 为 14.55 ms、Loss 为 9.99 ms、Backward 为 35.86 ms、Optimizer 总跨度为 18.87 ms（含 1.13 ms 裁剪），派发后同步为 12.01 ms。同步墙钟与 GPU 区间重叠。新数据口径与原始常驻输入不同，工作区同时有回归任务运行。旧 14/30 的单一根因仍未确定。[首轮](../outputs/fa2_fla_operator_audit/staged.json) · [带遥测运行](../outputs/fa2_fla_operator_audit/staged-telemetry.json) · [NVML](../outputs/fa2_fla_operator_audit/staged-telemetry.nvml.csv)

## 可复现入口

逐层钩子另外记录 CE 输入、监督目标、CE 输出及其 VJP，MHA 各层还记录 RoPE 后的 Q/K/V。两个微批的第 0 层 Q 完全一致。CE 输入梯度最大差在 FA2 对照中为 6.64e−9，在 FLA 对照中为 9.06e−9。实际发射的 CUDA 算子包括两种块宽共同使用的 `chunk_kda_bwd_kernel_dhu_dv`、`chunk_kda_bwd_kernel_wy_dqkg` 和 `chunk_kda_bwd_kernel_intra`。[逐层记录](../outputs/fa2_fla_operator_audit/loss-chain.jsonl) · [Chunk 32 kernel](../outputs/fa2_fla_operator_audit/kernels-32.json) · [Chunk 64 kernel](../outputs/fa2_fla_operator_audit/kernels-64.json)

局部代价测试为单次进程、512 Token、2 Head × 64、Chunk 64、保存状态、5 次预热及 20 次训练算子前反向。CUDA 事件 P50 基线为 3.115 ms，归一化候选 2.512 ms，补偿 u 候选 3.422 ms。相对起始 allocated 的峰值增量分别为 3,420,160、4,087,808、3,420,160 字节。顺序测量和共享 GPU 负载限制了性能归因，不能从局部数值推导训练吞吐排名。[算子计时](../outputs/fa2_fla_operator_audit/cost.jsonl)

在 WSL 仓库根目录执行 `bash outputs/fa2_fla_operator_audit/reproduce.sh`。本地数据集和 Tokenizer 路径沿用原 512 Token 门禁文件。生成目录由脚本打印，或指定全新的 `NANOCHAT_AUDIT_OUT`。独立探针均可用 `python -m scripts.<模块> --help` 查看入口。正式状态和未完成验证见[修复清单](fa2-fla-bug-fix-report.md)。

只重放短卷积补丁时运行 `NANOCHAT_AUDIT_OUT=$(mktemp -d) bash outputs/fa2_fla_operator_audit/test-conv-patch.sh`。脚本打印实际加载的 FLA 源码副本路径，并在任一卷积指标超差时失败。全套诊断完成后，`reproduce.sh` 另行检查两个真实更新门禁，任一门禁失败即以 BLOCKED 和非零状态退出。独立的 `bash outputs/fa2_fla_operator_audit/frozen-regression.sh` 会创建源码快照并运行仓库 pytest，默认将新日志写入临时目录。

