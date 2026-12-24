# 混合优化器数学与恢复审计

本文与 [总报告](FULL_REPOSITORY_AUDIT.md) 使用相同的本地内容 SHA 和验证环境。遵守仅审计本地文件的要求，未访问版本库。优化器初审 SHA-256 为 `329df12f39576aa786cee74e1e401a635181a2935de3bb7c4de1daabf116d4e4`，同期 `nanochat/gpt.py` 为 `ffaf02a22f19…`。

## 修改前记录

BASE、SFT 和 chat_rl 通过 `GPT.setup_optimizer` → `MuonAdamW.step` → 组预检 → 归约和裁剪 → AdamW 或 Muon → 回收分片。普通 Stage 使用 `stage_optimizer.make_optimizer`，不经过这里。风险对应历史 B 数值、E 恢复、F 多卡一致性、I 参考缺失。初审只运行本地 CPU 数值探针，未更改训练文件。

1. **P0**　`nanochat/optim.py:48–67,348–385`。AdamW 的 β₂=0.999999999 转成 FP32 后等于 1，首步参数写入 NaN。ε=0 遇零梯度也产生 NaN。β₁=0.99、LR=1e38、WD=0 的偏置校正令首步写入负无穷。上述输入仍记录成功步。已证实的触发面是自定义参数组及恶意或损坏的超参数，正常 GPT 默认组没有这些取值。
2. **P1**　同文件 `_compute_adamw`。直接使用 FP16 存储参数和矩，g=2000、β₂=0.95，首步返回成功，二阶矩为 inf。仓库 FP16 计算通常保留 FP32 参数，不能把这个案例归结为正常 BASE 必然失败。
3. **P1**　`adamw_step_fused` 单独输入 FP32 梯度 2e19，二阶矩由先算平方导致 inf，参数停在 1。公开组合步骤因 FP32 全局范数非有限而主动中止。1.84e19 走组合步骤可更新到 0.99000001。需要保护单独调用，同时保留标准参数和计算公式。
4. **P2**　BF16 的 5 次极分解迭代在小矩阵上偏离 FP64，需量化多步后果，禁止仅为缩小测试差异修改默认配置。

拟只改 `nanochat/optim.py` 与新建 `tests/test_optimizer_numeric_audit.py`。将无效配置的拒绝提前到写入前，复用现有 rank 投票。保留历史 B 导入、无梯度拒绝、零衰减与有效的零动量。主要风险为旧状态兼容、标量检查开销和额外的同步。验收包括原失败示例、独立 FP64 奇异值多项式与 AdamW、混合模型组覆盖、四步真实参数差、恢复、双进程 Gloo 及真实 BASE 入口。未取得同硬件 A/B 不作性能结论。

## 修复范围与判据

修改后 `nanochat/optim.py` SHA-256 为 `c52e4552af7fa0545ebc3d3632cbd5770b3c60982616d5292a97c832d51e35ec`。下文以该文件行号及初审 GPT 行号定位。测试均在 `tests/test_optimizer_numeric_audit.py`，下文列起始行。

|优先级|修改位置|验收与实测|
|---|---|---|
|P0 数值系数|`_coefficient_error` 234、`_validate_step_inputs` 372、`load_state_dict` 510|按 FP32 实际转换后的 β 和 ε 检查偏置修正，验证 Muon 动量和 β₂ 范围。测试 189、252 行将错误注入到动态组及检查点，验证拒绝且原权重和矩未改写。|
|P1 低精度状态|`_validate_step_inputs` 414|FP16 参数要求显式 FP32 AdamW 状态，Muon 应使用 FP32 主参数。测试 203 行复现原溢出并核对 FP32 二阶矩约 200000。没有修改正常模型的 FP16 混合计算。|
|P1 梯度平方|`adamw_step_fused` 56、`_compute_adamw` 739|低层函数独立调用也检查平方范数。组合入口复用整个梯度窗口的预检结果，没有增设每参数 GPU 标量读取。216 行在前述极值下验证拒绝、原参数与两个矩不变及邻近可表示值正常更新。低层接口依旧要求上游提供合法系数及矩类型，不适合作为独立训练入口。|
|P1 重复参数|`_validate_step_inputs` 410–413|同一参数放入单组两次可能被框架接受。264 行验证动态重复被拒绝，普通、SwiGLU 和 MTP 三种配置按对象身份核对实际可训练集合、所属算法及唯一性。|

不改变既有学习率、正常参数的数学公式、模型保存结构或推理。恢复旧状态时拒绝非法系数，历史 B 局部状态可导入；训练过的完整续训仍需 `require_initialized=True`。测试未证明每一个来源未知的损坏状态都能被发现，例如相同形状的矩按错误参数顺序写入。公开组合入口的保护也不能替代对每一步更新后权重的全面有限值检查。

## 实际参数及算法

`nanochat/gpt.py:424–512 GPT.setup_optimizer` 以 d 为隐藏宽度，α = √(768/d)。下表为函数默认值，调用方可以调整基础率。AdamW 的显式 `adamw_weight_decay` 会覆盖所有 AdamW 组，和 Muon 的 WD 分开。

|参数|算法与学习率|系数|默认 WD|
|---|---|---|---|
|独立 LM Head|AdamW，0.004α|β=(0.8,0.96)|0.01|
|词表、PLE lookup、可选 ngram、视觉位置表|AdamW，0.2α|β=(0.8,0.995)|0.001|
|resid_lambdas|AdamW，0.005|β=(0.8,0.95)|0.05|
|x0_lambdas|AdamW，0.5|β=(0.96,0.95)|0|
|smear_gate、smear_lambda、backout_lambda 中启用训练者|AdamW，0.2|β=(0.8,0.95)|0|
|注意力、FFN、路由和专用 MTP 等矩阵|Muon，0.02 × √max(1,行/列)|动量 0.95，β₂=0.9，默认 5 次迭代|函数默认 0，BASE 传入调度值|

标准 `F.rms_norm` 无单独可训练增益，标准线性投影无 bias，不能凭名称臆造额外组。主干变体若引入非二维参数须另做分组审查。MTP 专用参数在只训练主目标时通过 `nanochat/training_routes/mtp.py::freeze_auxiliary_decoder` 冻结并移出 Muon 组。Stage 的标准 AdamW 与 CPUAdamW 经 `nanochat/training_routes/stage_optimizer.py:44`，不共享上表组率和防护。

### AdamW 数值

先对参数乘 1−ηλ。m 与 v 分别对梯度和梯度平方做指数滑动平均，校正后采用 η(m/(1−β₁ᵗ))/(√(v/(1−β₂ᵗ))+ε)，ε=1e−10 在根号外。测试 159 行以独立 FP64 公式核对非连续 13×3 参数，连续四步各输入不同固定梯度。相对二范数误差如下。

|步|参数|一阶矩|二阶矩|
|---:|---:|---:|---:|
|1|2.97e−8|5.46e−8|2.22e−7|
|2|4.38e−8|6.31e−8|2.24e−7|
|3|6.83e−8|5.93e−8|2.29e−7|
|4|8.74e−8|6.10e−8|2.17e−7|

第二步复制参数和状态到新实例，第三和第四步的参数、两个矩和步数均与连续分支逐位一致。该试验单独验证优化器状态，进程级恢复见下方入口测试。

### Muon 数值

`nanochat/optim.py:142–217 muon_step_fused` 更新 m←μm+(1−μ)g，再计算 (1−μ)g+μm，均衡各行，按可选 block_rows 分块。归一化分母为 1.01‖X‖F+1e−6。高矩阵使用 XᵀX，宽矩阵使用 XXᵀ。多项式输出恢复为原形状后做 Frobenius 范数校正与按行或列的 NorMuon 缩放。衰减只作用在参数与更新方向乘积非负的位置，零梯度时也可能衰减。组内以首参数承载一阶矩和因子化二阶矩。

独立参考 `tests/test_optimizer_numeric_audit.py:15–87` 直接用 FP64 SVD，对奇异值施加 aσ+bσ³+cσ⁵ 后重建。共享仓库系数表，独立于 Gram 乘法和转置分支。8 步系数另由 `tests/test_muon_gdn.py` 重新生成对照。捕获实际算子最后一次多项式输出，单独比较后处理前结果，避免归一化掩盖误差。每次两张矩阵、四个连续更新，种子 139。覆盖 1×1、7×7、19×5、5×19、24×8 每四行分块、32×128、7×13 乘 1e−10、13×7 乘 1e16、3×3 全零及 7×7 秩一。

|内部计算与迭代次数|多项式输出最大相对误差|参数最大相对误差|动量最大相对误差|因子化二阶矩最大相对误差|
|---|---:|---:|---:|---:|
|FP32，5|7.73e−6|2.15e−6|2.60e−7|6.57e−6|
|FP32，8|1.30e−6|3.15e−7|2.60e−7|8.54e−7|
|BF16，5|0.20930|0.04360|2.60e−7|0.117|
|BF16，8|0.04387|0.01259|2.60e−7|0.02884|

BF16 限于多项式一段，权重和动量为 FP32。5 次 BF16 最大偏差来自秩一输入，普通高矩阵也达 11.8%。参考检验的是指定迭代算法，真实极分解 UVᵀ 并非该近似的严格输出。测试中的 BF16 上界用于发现回归，不能作为长期质量可接受的证据。对正式配方需分别持久记录迭代次数和计算精度，使用相同数据轨迹继续比较验证集指标和成本。

## 执行记录与结论

WSL Linux、Python 3.12、PyTorch 2.9.1+cu128，单 CPU 线程，CUDA 设备不可见。以下命令在已激活的本地环境执行。CPU 调用与生产相同的未编译函数体，未据此声明验证了 Inductor 或 GPU 融合实现。

~~~bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1
python -B -m pytest -q -p no:cacheprovider --tb=short -rs tests/test_{optimizer_numeric_audit,optimization_audit_regressions,optimizer_gradient_policy,lr_policy,muon_gdn,embedding_precision_optimizer,model_optimization_config,precision_policy,base_signal_resume,chat_rl_entry_smoke,sft_trajectory}.py
python -B -m pytest -q -s -p no:cacheprovider tests/test_optimizer_numeric_audit.py
~~~

第一轮定向 110 通过，6 跳过，123.56 秒。4 项需要 GPU，2 项为显式启用的 SFT 进程比较。之后增加低精度舍入和异常 Muon 动量两项，独立文件复跑 16 通过，3.91 秒。两次有重叠，不相加。真实 BASE 入口的 SIGTERM 保存恢复、chat_rl 入口带微型任务的零目标跳过与恢复、Gloo 两进程裁剪和错误投票已覆盖。历史 A、G 的预取和 KV Cache 不在改动调用链，数据、目标及调度未更改。NCCL、异步硬件故障、极大参数模型、同一 GPU 上的吞吐和显存对照均未验证。

另行执行 `NANOCHAT_RUN_SFT_TRAJECTORY=1 python -B -m pytest -q -p no:cacheprovider --tb=short tests/test_raw_logits_precision.py tests/test_sft_trajectory.py`，12 项通过，52.90 秒。其中首次跳过的两项 SFT 进程恢复已补验，分别注入保存后进程退出和更新后 SIGTERM。4 项 GPU 验证以总报告为准。

**PASS WITH LIMITATIONS** 仅适用于上述 CPU 数值、错误拒绝、分组和恢复测试。正式 BF16 训练的有效更新与低精度风险另见 [精度报告](PRECISION_AUDIT.md)。
