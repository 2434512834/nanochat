# 训练算法与可移植性复核

本轮按 [目录](catalog.json) 的 `id` 追踪 96、99、109、110、111。读取对应项目默认分支的 README 和具体实现文件，按实际调用链审查。下文短哈希为公开文件的 blob SHA 前 12 位，只标识读取的文件。分支链接可能更新。维护状态只据 GitHub 仓库的归档标记，未归档不保证近期仍有维护者响应。没有执行外部代码、下载其模型或将其训练跑分当成本地结果。

|编号|身份与维护状态|主要处置|本轮变更边界|
|---|---|---|---|
|96|[Meta Lingua](https://github.com/facebookresearch/lingua)，main，未归档|A 已有阶段调度，F 倒数衰减待比较|检查本地调度和恢复。没有替换调度器|
|99|[modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt)，master，未归档|D 多卡记录配方，F 双动量待验证|本地实跑已有混合优化器与全 AdamW，没有移植上游 ANVIL|
|109|[原始 DPO 实现](https://github.com/eric-mitchell/direct-preference-optimization)，main，未归档|A 原始目标，B 成对批处理值得试验|核对本地 loss 与梯度。尚未改变成对前向|
|110|[Microsoft LMOps / MiniLLM](https://github.com/microsoft/LMOps/tree/main/minillm)，main，父仓库已归档|A 局部反向 KL，C 采样策略校正，F 完整复现|核对本地 KL 数值。没有声明等价于 MiniLLM 的序列训练|
|111|[清华大学团队 MiniPLM](https://github.com/thu-coai/MiniPLM)，main，未归档|C 离线差分选样，E 本地更严格的身份校验应保留|定位 Excel 错链和文档公式歧义。未改变训练数据|

## 96 · Lingua

**真实入口。** [启动说明](https://github.com/facebookresearch/lingua/blob/main/README.md#L39-L46) 的本地命令为 `python -m apps.main.train config=apps/main/configs/debug.yaml`，并提供 torchrun。实际 [训练函数](https://github.com/facebookresearch/lingua/blob/main/apps/main/train.py#L415-L445)（`42c5fe551368`）按累积步数缩放 loss，决定何时同步梯度、裁剪、更新和推进调度器。其 [模型封装](https://github.com/facebookresearch/lingua/blob/main/apps/main/transformer.py#L75-L121) 组合词表、Transformer、RMSNorm 及可选共享输出头，按注意力实现构造因果掩码。数据从预切分 JSONL 流式读取，[多源混合状态](https://github.com/facebookresearch/lingua/blob/main/lingua/data.py#L64-L104) 包括源位置和混合 RNG。训练状态保存累计计数和学习率状态，[分布式检查点](https://github.com/facebookresearch/lingua/blob/main/lingua/checkpoint.py) 以及 [评估触发](https://github.com/facebookresearch/lingua/blob/main/apps/main/train.py#L525-L567) 属于同一训练生命周期。

**核心差异。** [lingua/optim.py](https://github.com/facebookresearch/lingua/blob/main/lingua/optim.py#L73-L167)（`49f800806316`）用统一的 fused AdamW 和 LambdaLR。WSD 支持周期设置。令 r 为最低比例，u 为衰减段完成度，则该段系数为 1/(1−u+u/r)。例如 r=0.1、u=0.5 时约 0.1818，线性和半余弦在中点均为 0.55。训练初始索引也不同，Lingua 的正预热段按 step/warmup，不能直接拿其峰值与本地首步对齐。该函数的最低比例作除数，试验应排除 r=0。

[本地实现](../nanochat/training_routes/decay.py#L35) 已具备预热、平台与多种末段曲线。WSL 实际调用 `base_lr_multiplier(i,10,2,0.4,0.1,"cosine")` 得 0.5、1、1、1、1、1、0.86820、0.55、0.23180、0.1。对于有效监督 token 数不等的本地 SFT 窗口，应保留全局有效监督量，避免机械照搬等权 microbatch。引入倒数衰减仅需标量运算，预期额外显存很小，但积分学习率明显变化，需匹配总 token、恢复边界与累积学习率后比较留出集，尚无实测速率或质量增益。移植整个分布式框架的成本和依赖远高于单独增加曲线试验。

## 99 · modded-nanogpt

**版本辨析。** [当前启动器](https://github.com/KellerJordan/modded-nanogpt/blob/master/run.sh) 以八进程运行 [train_gpt.py](https://github.com/KellerJordan/modded-nanogpt/blob/master/train_gpt.py#L75-L116)（`56cb2c62dc86`），当前短程赛道从 `track_1_short` 引入模型、调度器和更新管理器。[记录环境](https://github.com/KellerJordan/modded-nanogpt/blob/master/README.md#L78-L110) 使用八张 H100。不能用历史单文件 Muon 代码概括这次读到的入口。

[TrainingManager](https://github.com/KellerJordan/modded-nanogpt/blob/master/track_1_short/training.py#L24-L78) 将 QK、VO、MLP 矩阵组交给 ANVIL，标量等使用 Adam，ngram 与 value embedding 有单独更新节奏。[核心算法](https://github.com/KellerJordan/modded-nanogpt/blob/master/track_1_short/optim/anvil.py#L32-L99)（`8e835a31caf5`）保留两路 FP32 速度状态，快路和慢路用不同指数平滑，按阶段融合后做 Nesterov 前瞻及 BF16 白化迭代。高矩阵优先计算较小的 XᵀX，复用迹进行归一化。还存在 [分阶段 MTP、窗口与批量](https://github.com/KellerJordan/modded-nanogpt/blob/master/track_1_short/schedule.py#L11-L77) 与 [图捕获预热](https://github.com/KellerJordan/modded-nanogpt/blob/master/train_gpt.py#L194-L246)，包括 FP8 刷新、预取以及通信时序。为编译预热保留的初始状态，不能直接作为跨进程恢复完整性的证据。

**移植判断。** [本地 Muon](../nanochat/optim.py#L142) 已有高宽矩阵分支、行均衡、极分解近似、因子化二阶矩和可选分块。单独增加一路 FP32 速度的理论增量为每个矩阵元素 4 字节，另计临时张量和检查点；多卡所有权和状态迁移必须同时处理。上游两路混合的关键切换点为第 514 步，本轮 224 步基准根本覆盖不到该区间。[本地 A/B](../实验报告/研究对照/BENCHMARK_RESULTS.md) 仅验证单卡当前混合算法与全 AdamW，不能作为 ANVIL、延迟收集或图捕获的性能证据。建议先做单矩阵独立数值和跨切换点恢复试验，确认受益再考虑多卡。当前八卡布局及定制 Triton/FP8 依赖不进入 4060 Ti、3090 默认配置。

## 109 · Direct Preference Optimization

[train.py](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/train.py#L21-L48) 装配策略、可选参考模型和指定 Trainer。实际 [trainers.py](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/trainers.py#L45-L115)（`a7ac2f69ee8a`）先对齐下一个 token，屏蔽 −100 位置，计算回答 log 概率。原始 DPO 对策略和参考各取 chosen 与 rejected 的序列对数概率差，用 β 缩放两差之差，再取负 log-sigmoid。参考自由模式、偏好标签平滑与 IPO 有额外分支，不能混入默认 DPO 对照。[拼批](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/trainers.py#L210-L244) 将两侧补齐合并，策略与参考各一次前向。训练支持梯度累积、warmup、裁剪、奖励差与偏好准确率评估，[保存](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/trainers.py#L401-L427) 分开写策略、优化器和调度器。

本地 `python -m scripts.chat_dpo` → [stage_train](../scripts/stage_train.py) → [make_objective](../nanochat/training_routes/objectives.py#L8) → [preference_loss](../nanochat/training_routes/preference.py#L5) → [dpo_loss](../nanochat/stage_objectives.py#L6)。本地目标已提前对齐，重复移位将出错。标准 DPO 用回答总分，本地 IPO 显式按回答长度处理，不能从标准 DPO 对齐推导 IPO 同样对齐。对 64 对 FP64 分数、β=0.2、种子 73，独立使用 logaddexp 对照原始 DPO，最大 loss 差 0，最大梯度差 2.78e−17。

本地当前按两条候选分别调用参考与策略。若改为成对拼批，有机会减少前向调度次数，但填充长度、长短不均、峰值显存和额外激活会影响实际收益。下一项实验应以相同回答 token 掩码、长短混合输入和相同参考模型，比较 chosen/rejected 分数、参数梯度及多步偏好准确率。未经验证不合并。这里的前向调用数比较只涉及基本路径，未声明真实吞吐翻倍。

## 110 · MiniLLM

[GPT-2 示例脚本](https://github.com/microsoft/LMOps/blob/main/minillm/scripts/gpt2/minillm/train_base_xl.sh#L41-L93) 调用 [train_minillm.py](https://github.com/microsoft/LMOps/blob/main/minillm/train_minillm.py#L52-L97)。所读示例明确包含 FP16 教师、DeepSpeed ZeRO-1、混合采样、奖励缩放和单步正则。[采样器](https://github.com/microsoft/LMOps/blob/main/minillm/minillm/sampler.py#L67-L132)（`509a3f2c262c`）在学生或师生混合轨迹上取得教师与学生 log 概率，计算采样校正权重及奖励。[损失实现](https://github.com/microsoft/LMOps/blob/main/minillm/minillm/losses.py#L27-L109)（`f3325c80cf33`）按剩余轨迹聚合回报、可选长度标准化和白化，使用新旧策略概率比、重要性权重和裁剪项。单步正则使用师生交叉熵减去学生熵。[训练器](https://github.com/microsoft/LMOps/blob/main/minillm/minillm/trainer.py#L226-L306) 负责实际 backward 和 step，另有 rollout、预训练评估及导出模型路线。归档仓库中的固定依赖需单独验证，不应视为当前维护的运行环境。

本地 `python -m scripts.distill_train` 支持 [reverse、forward、topk](../nanochat/training_routes/distillation.py) 及 [学生采样和多候选挑选](../scripts/stage_train.py#L539-L555)。本地 reverse 计算给定前缀下学生分布对教师的 KL，学生轨迹采样后还可选损失最大的候选。这条路径没有完整 MiniLLM 中混合分布的重要性权重、未来奖励与策略梯度。独立 FP64 对照采用 2×3×7 分数、一个忽略目标、温度 2、软权重 1，逐词显式求和学生概率乘两边 log 概率差，再乘温度平方；loss 绝对差 2.04e−7，学生梯度最大差 2.24e−8。

建议先固定教师版本、分词器、回答 mask 与随机状态比较教师回答 CE、当前反向 KL 及学生采样。引入完整轨迹目标会增加教师前向、生成缓存、旧策略分数和重要性权重存储，且两边词表和截断分布必须兼容。算力、显存、奖励方差和续训数据身份均未验证，完整路线保持研究状态。

## 111 · MiniPLM

**身份纠正。** Excel 的 B112 链接落到 MiniLLM。根据 [原论文](https://arxiv.org/abs/2410.17215) 和 [发布仓库](https://github.com/thu-coai/MiniPLM) 核验，MiniPLM 是另一条预训练数据选择路线。未改原始工作簿。

1. [教师推理脚本](https://github.com/thu-coai/MiniPLM/blob/main/scripts/miniplm/difference_sampling/1.8B.sh#L62-L78) 启动 `inference.py`，[PretrainLMInferer](https://github.com/thu-coai/MiniPLM/blob/main/pretrain/inferer.py#L186-L209) 获取非整体平均的语言模型损失，分别保存大模型及小参考模型分数。
2. [compute_difference_scores.py](https://github.com/thu-coai/MiniPLM/blob/main/scripts/miniplm/difference_sampling/compute_difference_scores.py#L28-L38)（`d51d4288b27d`）实际用小模型分数减大模型分数。[README](https://github.com/thu-coai/MiniPLM/blob/main/README.md#L40-L53) 展示的对数比值与这个操作不同。复现代码时必须明确采用哪一个定义。
3. [construct_pretrain_data.py](https://github.com/thu-coai/MiniPLM/blob/main/scripts/miniplm/difference_sampling/construct_pretrain_data.py#L35-L51)（`1b69805708f9`）按分数降序截取指定比例，随后把保留索引按原位置排序。分数长度与数据集长度不符仅发出警告，本地不宜照搬。
4. [200M 配方](https://github.com/thu-coai/MiniPLM/blob/main/scripts/miniplm/pretraining/qwen/200M.sh#L56-L94) 经 DeepSpeed 启动 [train.py](https://github.com/thu-coai/MiniPLM/blob/main/train.py#L43-L56)，MiniPLM 接入 [PreTrainer 的语言建模目标](https://github.com/thu-coai/MiniPLM/blob/main/pretrain/trainer.py#L37-L51)。教师成本主要在离线打分，学生预训练不需要同驻在线教师。选样完成后还可重新分词。

本地 `--sampler hard` 按候选当前目标进行选择，和冻结教师与参考模型的全量差分排序含义不同。建议在训练分片上单独生成按内容 SHA、两模型身份、分词规则、有效 token 数和版本关联的只读分数表。若分数缺失、重复、错位或非有限须中止生成。划分验证集在前，入选训练数据另发 manifest。先比较相同有效训练 token 预算下的随机对照和差分子集，并统计来源、长度及低频中文覆盖。该方向需要两轮离线推理和额外磁盘，不应以节省学生阶段显存推断总成本下降。本次没有执行教师打分，也未改变任何分片。

## 本地证据与边界

- 在 WSL 隐藏 GPU、单 CPU 线程运行 `python -B -m pytest -q -p no:cacheprovider --tb=short tests/test_training_routes.py -k 'distill or preference or policies'`，10 项通过，23 项未选，3.22 秒。覆盖现有蒸馏、空监督、偏好梯度方向与本地调度端点。数值探针先以 torch.manual_seed(73) 顺序生成 2×64 策略与参考双精度正态分数，再生成两份 2×3×7 单精度蒸馏分数，目标取 [[1,2,−100],[2,3,5]]。未运行外部训练器。
- [统一基准](../实验报告/研究对照/BENCHMARK_RESULTS.md) 记录现有实现的速度、峰值显存、验证结果及恢复差异。未实测的上游技术均未声称性能收益。以上五项只增加研究证据，未在这份复核中改写默认配置或导入外部实现。
