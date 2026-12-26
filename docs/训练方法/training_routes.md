# 模型训练策略路由

在 WSL 的项目根目录执行。以下命令使用已有虚拟环境，假设已准备好相应的语料、分词器或源检查点。所有新算法均可选，默认保持原有稠密模型及各阶段目标。实现目录为 `nanochat/training_routes/`。

## 如何选参数

| 训练入口 | 参数 | 实现与限制 |
|---|---|---|
| base_train、chat_sft、三个阶段入口 | `--recompute off/block/alternate/mlp` | recompute.py。alternate 重算偶数下标层，mlp 只重算前馈。缓存推理不重算 |
| 同上 | `--loss-chunk-size 0` | 正数限制硬标签交叉熵、偏好或 RLVR 动作计分每次投影的词元数。偏好和 RLVR 会先选取监督位置，保留完整上下文。需要加载教师模型的蒸馏使用 `--kd-chunk-size` |
| chat_sft | `--sparse-lm-head-capacity K --loss-chunk-size N` | 正整数 K 是每个微批可选出的最大位置数。容量内先选行再按 N 分块，超出 K 时按原序列分块。分区加权仍用完整累积窗口的计数 |
| rlvr_train | `--loss-chunk-size N` | 正数自动选择动作行，并将当前、旧策略和参考模型的输出投影限制为每块至多 N 行。PPO 价值头和 GSPO 序列比例保留原有口径。只需选行时可单用 `--rlvr-active-only` |
| distill_train | `--response-active-only --cuda-graph off --loss-chunk-size N` | 纯文本教师回复的硬标签训练。保留提示和工具上下文，只为回复标签分块投影。不能同时传 `--teacher-dir` |
| base_eval | `--bpb-loss-chunk-size 0` | 只作用于原生 GPT 的 BPB 或分桶 BPB，不改变序列长度。CORE 和采样沿用原设置 |
| base_train、三个阶段入口 | `--lr-decay linear/cosine/sqrt` | decay.py。只替换衰减阶段曲线，保留原预热和默认线性曲线 |
| base_train | `--experts 0 --expert-top-k 1 --shared-expert` | experts.py。默认关闭专家和共享分支。开启时要求专家总数大于 K。每个专家使用完整 FFN 宽度，显存随专家数增长。单设备稀疏分发，不支持 FP8 |
| base_train | `--router-balance 0 --router-z-loss 0` | 负载比例与平均概率的点积乘专家数，以及路由 logits 的 logsumexp 平方。按层取均值，按有效目标数加权 |
| base_train | `--rope-mode native/linear/ntk --rope-factor 1` | rotary.py。线性位置插值或静态 NTK 频率缩放。仍须配置 max-seq-len 和足够的训练数据 |
| base_train | `--mtp-depth 0 --mtp-weight 0.1` | 深度为额外预测数，默认复用最后一层 FFN。对各深度的损失求和后除以深度。遇到 BOS、忽略标签或显式文档切换时停止跨界监督。验证损失仍只计算下一词 |
| base_train | `--mtp-attention --mtp-depth N --mtp-block-attention` | 专用 MTP 解码器可选按查询分块的 SDPA，N 为正数。旧断点默认关闭，续训沿用保存值 |
| cpt_train、distill_train、chat_dpo | `--data-guard off/reject/dedup` | sampling.py。reject 检查训练与验证编码样本完全相同的情况。dedup 还按读取顺序在各训练源间保留首份。任何来源被清空时停止。额外占用主机内存 |
| 同上 | `--sampler uniform/length/hard/fair` | 先按任务配方选数据源。length 从最短的 `--initial-fraction 0.25` 逐步扩至全集。hard 对 `--hard-candidates 4` 个候选额外前向并取损失最高者。fair 按份额选择来源，在每个来源内按轮次无放回抽样 |
| 同上 | `--example-storage disk --sampler length` | 搭配 reject 或 dedup 时，扫描过程中一并记录保留样本的最大输入长度，稳定排列磁盘偏移。等长样本保持原顺序 |
| 启用持续学习的原生模型 | `--continual-config` 对应 JSON 中的 `replay_chunk_size` | 顶层非负整数。设为正数时，回放训练及保留能力评测只按监督位置分块投影，默认 0。续训需保持原始配置 |
| 同上 | `--optimizer adamw/cpu-adamw --compute-dtype float32/bfloat16` | stage_optimizer.py。CPU 选项同步传输梯度与权重，在主机保存 FP32 主副本及 AdamW 状态。适合显存紧张且可接受传输开销的情况 |
| 同上 | `--parallel single/data` | parallel.py。torchrun 启动，各进程持有完整模型，按全局有效 Token 数或偏好对数归一化，累积后同步梯度。共享输出目录，恢复需相同进程数和阶段参数 |
| chat_dpo | `--preference dpo/ipo/simpo/orpo/kto` | DPO 累计对数概率。IPO、SimPO 和 ORPO 分别按回答长度归一化。SimPO 使用 `--simpo-margin 0.5`。KTO 汇总单条回复的对数概率比及分离梯度的 KL 后计算效用。五种目标均可分块 |
| chat_dpo | `--batch-preference-pairs` 或 `--reference-cache-size N` | 前者只适用于离线稠密成对目标，后者只缓存离线 DPO、IPO 的冻结参考分数。两者互斥，均可配合 `--loss-chunk-size N` 使用 |
| distill_train | `--kd-loss forward/reverse/topk` | distillation.py。在线教师使用同一分词器。topk 在教师最高 `--teacher-top-k 32` 个类别上归一化，学生仍按全词表归一化。教师仍计算完整 logits |
| distill_train、cpt_train | `--kd-active-only --kd-chunk-size N` | 同分词器按监督位置分块。distill_train 的 `--cross-tokenizer --kd-chunk-size N` 自动启用有效位置选择，按回复公共字节边界分块，仅限单个离线教师、正向或反向 KL、软目标权重 1 |
| chat_rl | `--advantage center/grpo/rloo` | advantages.py。组内中心化、按总体标准差归一化或留一基线。只改变优势估计，保留原有在线策略更新 |
| chat_rl | `--rl-active-only` | 按采样动作掩码选择投影位置，保留采样结束动作。空微批和全有效微批沿用原路径。rlvr_train 使用独立的 `--rlvr-active-only` |

[第五轮开发记录](../项目复核/llm_recheck_round5.md)说明偏好、跨分词器、RL 与 BPB 选项的边界和待验收范围。分块或稀疏输出可能改变舍入、显存和吞吐。训练与续训应保持相同的分块和稀疏设置。

[第六轮开发记录](../项目复核/llm_recheck_round6.md)说明稀疏 SFT、RLVR、纯文本回复训练的分块选项和数据管线改动。旧 SFT 或 RLVR 断点缺少实际分块记录时，续训保留此前的稀疏或动作计分方式。有限顺序 FIM 必须能从原状态确认切分种子。新增行为均待验证。

[第七轮开发记录](../项目复核/llm_recheck_round7.md)说明 MTP 分块、持续学习回放、专家并行采样、磁盘样本、公平采样和 CPT 覆盖率的改动。远程专家并行采样会在每个发布进程的主机内存中临时保存完整专家权重。上述改动尚未运行验证。

## WSL 示例

```bash
source ~/.venvs/nanochat-fa2-cu128/bin/activate

# 显存优先。先在相同数据和 batch 下比较峰值、吞吐及验证损失
python -m scripts.base_train --recompute block --loss-chunk-size 256 --lr-decay cosine

# 独立的架构实验。不要与旧稠密模型共用输出标签
python -m scripts.base_train --model-tag moe-exp --experts 4 --expert-top-k 2 \
  --shared-expert --router-balance 0.01 --router-z-loss 0.001 \
  --mtp-depth 1 --mtp-weight 0.1 --independent-documents

# 两进程 CPU 验证。多 GPU 主机可改为 --device cuda，每个进程使用一张显卡
python -m torch.distributed.run --standalone --nproc-per-node=2 -m scripts.cpt_train \
  --parallel data --device cpu --source-dir "$SOURCE" --source-step "$STEP" \
  --output-dir "$OUTPUT" --train "$TRAIN" --validation "$VALID" \
  --steps 100 --sampler length --data-guard dedup

python -m pytest -q tests/test_training_routes.py tests/test_parallel_stage_routes.py
```

Base 的架构参数随模型配置绑定。旧版本默认字段不进入规范化指纹。Base 恢复从检查点继承训练策略。阶段训练恢复时重复提供相同的非默认参数。CPT、蒸馏和 DPO 分别使用 scripts.cpt_train、scripts.distill_train 和 scripts.chat_dpo。RSI 内部使用 scripts.post_train.run 保留通用验证集门槛。

## 实验边界

稀疏专家使用逐专家索引分发，可能触发编译图切分。吞吐、最佳超参数和长期收敛需要分别测量。FLOPs 估算不含重计算、MTP 额外前向和路由分发开销。使用相同验证集、训练 Token 数和硬件分别对照每个选项。
