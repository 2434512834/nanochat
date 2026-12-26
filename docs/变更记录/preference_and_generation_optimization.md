# 偏好训练与直接生成的词表计算优化

## 1. 修改摘要

基线为 2026-12-24 的 `main@2771ac156d5a7d8de09b9da28bcf20c1e6e1974d`，与本地 `github/main` 一致。修改前 WSL Git 报告 44 项修改、2 项删除、115 项未跟踪，含行尾差异和进行中的训练与设备实验。本次所改的六个代码及测试文件原先干净。保留其余工作区改动，未写入历史模型、训练数据或原始表格。

清单的“开源训练项目”有 196 条记录，按 A2:F197 筛选，包含自动筛选范围以外的行。按实际调用路径选取第 2、3、8、18 行的代表实现核对源码，未逐仓运行全部条目。两个 P3 效率问题与本地现有接口匹配，无需新增运行依赖。

- [nanoGPT](https://github.com/karpathy/nanoGPT/blob/master/model.py#L167-L174) 和 [Megatron-LM](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/models/gpt/gpt_model.py#L884-L905) 支持只投影最后位置。原 `GPT.generate` 每步生成整个前缀的词表分数，随后仅取末位。现在调用已有 `logits_mode="last"`。只改变输出投影，注意力仍读取完整前缀。
- [Transformers](https://github.com/huggingface/transformers/blob/main/src/transformers/loss/loss_utils.py#L48-L69) 和 [nanochat](https://github.com/karpathy/nanochat/blob/master/nanochat/gpt.py#L465-L475) 把词表留在末维，合并批和时间维计算交叉熵。原偏好训练先将 [B,T,V] 调整为 [B,V,T]。新选项改用 [B×T,V]，保留已对齐标签、逐样本求和、FP32 归一化和归一化之前的掩码清零。

## 2. 影响范围和用法

- `nanochat/gpt.py` 的 `GPT.generate` 默认生效。原生蒸馏采样、在线偏好对、RLVR 的 `sample_group` 和 rollout worker 调用此路径，继续共用 Engine 的采样器。Engine 原本已经使用末位投影，不应把本次增益计入 Engine。未改 KV 布局或模型参数。
- 新的偏好实验可在原 `python -m scripts.chat_dpo` 命令中追加 `--flat-completion-ce`。支持 DPO、IPO、SimPO，可叠加 `--skip-prompt-logits`。经 `scripts/stage_train.py` → `nanochat/training_routes/stage_options.py` 的 `parse_routes` → `training_routes/objectives.py` 的 `make_objective.score` → `nanochat/stage_objectives.py` 的 `completion_logps`。策略和参考模型使用相同布局。SimPO 无参考模型。
- 新开关默认关闭，`stage_settings` 仅在启用时写入设置，续训需保持一致。RLVR 的 `backward_group` 和 Qwen 诊断调用仍走原交叉熵。BASE、MID、SFT、KD 损失与优化器代码未改。新旧数值路径可能产生不同训练轨迹，需分别记录实验配置。

## 3. 历史风险检查

|风险类别|适用范围和证据|结果|
|---|---|---|
|CUDA 生命周期|不引入新流、缓存、异步拷贝或主机读回。CUDA 入口、预取回归和多步更新|单卡通过，跨卡未验|
|数值稳定性|FP32、BF16、FP16，非连续输入、空时间轴、全掩码、NaN/Inf、独立参考梯度|通过，有归约差异|
|训练状态|偏好对边界、零信号、实际更新、RLVR 入口|见下方测试|
|生成与上下文|零预算、首末有效长度、超长拒绝、贪心与固定种子采样|通过|
|KV 和注意力|缓存实现不变，比较分块 Engine 与完整前缀生成，运行连续批处理和缓存回归|实测组合通过|
|检查点|DPO 训练中断、同配置恢复、双向拒绝切换开关|通过|
|数据和分词|未变更读取、解析、指纹或词表。小规模端到端测试覆盖数据入口|未重审全量语料|
|分布式|未改变通信顺序或梯度归约，CPU 多进程故障测试|多卡 NCCL 未验|
|性能|固定输入和权重、交错 A/B、CUDA Event、峰值分配|见第 7 节|

## 4. 新风险和处置

P2 兼容性风险来自浮点归约顺序变化，AdamW 可能放大接近零的梯度差异。初测未裁剪时 BF16 首步更新向量相对差约 2.16%，按阶段训练策略裁剪后的结果见下表。因此保留原训练默认值并锁定续训设置。末位矩阵乘法也可能在近似并列的候选上改变排序，不承诺任意模型、设备或跨版本在线采样逐位相同。

## 5. 测试结果

WSL2 Linux，Python 3.12.3，PyTorch 2.9.1+cu128，CUDA 12.8，RTX 4060 Ti 16 GB，tiktoken 0.11.0，pytest 8.4.2。使用现有 `nanochat-fa2-cu128` 环境。修改前 `python -m pytest -q tests/test_{kv_cache_gpt,completion_training,review_dpo_pair}.py` 通过 56 项。

新增回归位于 `tests/test_completion_training.py` 和 `tests/test_kv_cache_gpt.py`。初次扩展回归有 1 项因缺少 jsonschema 失败，从 uv 本机缓存安装到临时目录，未改项目依赖。最终命令如下。

```bash
deps=$(mktemp -d)
uv pip install --offline --target "$deps" jsonschema==4.26.0
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH="$deps:.:tests"
NANOCHAT_STAGE_TEST_DEVICE=cuda python -m pytest -q -rs tests/test_completion_training.py --tb=short
NANOCHAT_TEST_TEXT_CHAIN=1 python -m pytest -q -rs tests/test_{kv_cache_gpt,completion_training,review_dpo_pair,continuous_batch,engine,generation_config,context_policy,stage_prefetch,text_runtime_guards,raw_logits_precision,joint_control,rollout_budget_contract,stage_training,post_train,chat_rl_rollout,evidence_training,verified_bonus_only,text_curriculum_smoke,group_advantages,online_reward,reward_system,stage_input_integrity,cycle_gates,agent_environments,upgrade_paths,training_cycle,quality_routes,continual}.py --tb=short
```

- CUDA 定向 25 项通过，0 失败，0 跳过。包括两种交叉熵布局、参考模型无梯度、DPO 实际入口和中断恢复。
- 最终 28 个测试文件共 471 项通过，0 失败，0 跳过，耗时 209.84 秒。其中包括 CPU 小模型的分词、BASE 中断恢复、CPT、SFT、蒸馏、RLVR、DPO、生成及固定评测。CUDA 定向用例与该组部分重叠，未合并计数。

## 6. 数值正确性

固定种子 431，策略和冻结参考从同样权重开始。按阶段训练的 `make_optimizer` 建立 AdamW，学习率固定 1e-5，梯度范数裁剪至 1。使用同一偏好对连续更新三步。差异按全模型展平向量的 `||新−旧||₂ / ||旧||₂` 计算，更新向量是当前权重减去初始权重。

|计算精度|首步损失，两组相同|第三步损失，原 → 新|第三步裁剪后梯度相对差|首步 → 第三步更新相对差|第三步 Adam 一阶 / 二阶矩相对差|
|---|---:|---:|---:|---:|---:|
|FP32|0.69314718|0.58777535 → 0.58776450|1.78e-7|2.89e-5 → 1.29e-5|9.13e-8 / 1.52e-7|
|BF16|0.69314718|0.58983970 → 0.58985049|7.28e-5|1.52% → 0.89%|3.38e-5 / 2.62e-5|

两组裁剪后梯度范数约 1，第三步累计更新范数 FP32 约 0.09282、BF16 约 0.09281，均有实际更新。三步后两组贪心生成的 8 个 token 一致。同配置下中断恢复与连续运行的模型和优化器状态逐位相同，未更改测试容差。未独立逐字节比较 RNG 状态。

- 另用 CUDA 的 [2,9,32768] 随机 logits 和独立 FP64 log-softmax 参考比较，两种布局的样本总分最大绝对误差均小于 9e-6。新布局 FP32、BF16、FP16 的输入梯度最大绝对误差分别为 2.26e-7、1.71e-3、1.60e-4，包含回写输入精度的舍入。FP16 只用于算子和生成探针。
- CUDA 生成覆盖 1、2、31、128、512、1016 个提示 token，每次生成 8 个，使用贪心、温度 0.8 且 top-k 32、温度 1 无截断，种子 42。FP32、BF16、FP16 共 54 组，旧版全投影、新版末位投影和 Engine 分块预填充（块长 127）逐 token 一致。

## 7. 性能对照

单卡、未编译、SDPA，4 层，4 个查询头、2 个 KV 头，宽度 256，词表 32768，上下文上限 1024。种子 431，固定随机输入。每组从同一权重开始，交错顺序 ABBAABBAAB，取五轮中位数。DPO 每步一对，正负分支各长 512，前 256 个标签忽略，β=0.1。计入参考和策略前向、损失、反向、裁剪、AdamW，预热 2 步后测 6 步。生成固定 512 token 提示，贪心输出 12 token，预热一次后测十次。

|路径|CUDA Event 毫秒，原 → 新|GPU 耗时降幅|主机毫秒，原 → 新|有效 token/s，原 → 新|峰值分配 MiB，原 → 新|CPU %，原 → 新|GPU %，原 → 新|
|---|---:|---:|---:|---:|---:|---:|---:|
|DPO FP32|173.30 → 48.36|72.1%|159.96 → 45.90|3201 → 11154|816.4 → 816.4|108 → 108|98 → 93|
|DPO BF16|170.07 → 44.06|74.1%|163.84 → 45.32|3125 → 11298|767.5 → 767.5|104 → 97|98 → 93|
|直接生成 FP32|81.02 → 45.79|43.5%|74.31 → 41.99|161 → 286|434.2 → 187.1|109 → 109|60 → 43|
|直接生成 BF16|61.03 → 33.17|45.7%|61.82 → 34.35|194 → 349|414.9 → 169.7|97 → 98|67 → 36|

吞吐按同步后的主机墙钟计算，每步 512 个监督 token 或每次 12 个生成 token。WSL 主机时钟和 GPU Event 读数存在偏差，耗时降幅只用 Event。峰值为 `max_memory_allocated`，含常驻参考模型。CPU 为进程时间与墙钟比，GPU 为各轮结束时 nvidia-smi 设备利用率快照。机器上有其他测试进程，利用率仅作参考。以上不含数据读取、评测、存盘或编译。

复测时先用 `torch.manual_seed(431)` 初始化 CUDA 上的原生 GPT，复制一份冻结参考权重。依次在 CPU 用 `torch.randint(32768, (513,))` 生成两条序列，输入取前 512 个，标签左移一位，前半段设为 -100。将两对输入和标签事先放到 GPU，经 `make_objective("dpo", ...)` 的 `prepared` 参数传入。每轮重置权重和优化器，两组只切换 `flat_completion_ce`。生成比较使用第一条输入和未更新权重，调用基线提交与当前版本的 `GPT.generate`。

补测 BF16，双方都启用 `--skip-prompt-logits` 时，512 长度 DPO 从 127.70 降至 30.88 ms，峰值均为 575.5 MiB。长度缩短至 32 且关闭跳过提示时，DPO 为 29.93 → 29.57 ms，生成 34.34 → 33.21 ms，轮间波动大于差值，不能确认短序列有稳定提速。

## 8. 最终结论

**PASS WITH LIMITATIONS**。收益适用于上述单卡工作负载。未验证长期收敛、真实业务质量、不同 GPU、多卡 NCCL、所有注意力后端或全仓测试。需要复现已有训练时保持原开关和版本。新偏好训练可先用固定验证集比较同预算下的偏好准确率、胜率和保留能力。
