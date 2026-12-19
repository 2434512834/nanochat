# 模型训练策略路由

在 WSL 的项目根目录执行。以下命令使用已有虚拟环境，假设已准备好相应的语料、分词器或源检查点。所有新算法均可选，默认保持原有稠密模型及各阶段目标。实现目录为 `nanochat/training_routes/`。

## 如何选参数

| 训练入口 | 参数 | 实现与限制 |
|---|---|---|
| base_train、chat_sft、三个阶段入口 | `--recompute off/block/alternate/mlp` | recompute.py。alternate 重算偶数下标层，mlp 只重算前馈。缓存推理不重算 |
| 同上 | `--loss-chunk-size 0` | chunked_loss.py。正数为每块 Token 数。对硬标签交叉熵有效。SFT 的稀疏输出路径优先。偏好训练和在线 KD 不接受此选项 |
| base_train、三个阶段入口 | `--lr-decay linear/cosine/sqrt` | decay.py。只替换衰减阶段曲线，保留原预热和默认线性曲线 |
| base_train | `--experts 0 --expert-top-k 1 --shared-expert` | experts.py。默认关闭专家和共享分支。开启时要求专家总数大于 K。每个专家使用完整 FFN 宽度，显存随专家数增长。单设备稀疏分发，不支持 FP8 |
| base_train | `--router-balance 0 --router-z-loss 0` | 负载比例与平均概率的点积乘专家数，以及路由 logits 的 logsumexp 平方。按层取均值，按有效目标数加权 |
| base_train | `--rope-mode native/linear/ntk --rope-factor 1` | rotary.py。线性位置插值或静态 NTK 频率缩放。仍须配置 max-seq-len 和足够的训练数据 |
| base_train | `--mtp-depth 0 --mtp-weight 0.1` | mtp.py。深度为额外预测数。复用最后一层 FFN、词嵌入和输出层，对各深度的损失求和后除以深度。遇到 BOS 或忽略标签停止跨界监督。启用辅助项后训练 loss 含辅助项，验证 loss 仍只计算下一词 |
| cpt_train、distill_train、chat_dpo | `--data-guard off/reject/dedup` | sampling.py。reject 检查训练与验证编码样本完全相同的情况。dedup 还按读取顺序在各训练源间保留首份。任何来源被清空时停止。额外占用主机内存 |
| 同上 | `--sampler uniform/length/hard` | 先按现有任务配方选数据源。length 从最短的 `--initial-fraction 0.25` 逐步扩至全集。hard 对 `--hard-candidates 4` 个候选额外前向并取损失最高者 |
| 同上 | `--optimizer adamw/cpu-adamw --compute-dtype float32/bfloat16` | stage_optimizer.py。CPU 选项同步传输梯度与权重，在主机保存 FP32 主副本及 AdamW 状态。适合显存紧张且可接受传输开销的情况 |
| 同上 | `--parallel single/data` | parallel.py。torchrun 启动，各进程持有完整模型，按全局有效 Token 数或偏好对数归一化，累积后同步梯度。共享输出目录，恢复需相同进程数和阶段参数 |
| chat_dpo | `--preference dpo/ipo/simpo` | preference.py。DPO 使用累计对数概率。IPO 和 SimPO 按回答长度归一化。SimPO 省去参考模型，使用 `--simpo-margin 0.5`，准确率按超过该间隔统计 |
| distill_train | `--kd-loss forward/reverse/topk` | distillation.py。在线教师使用同一分词器。topk 在教师最高 `--teacher-top-k 32` 个类别上归一化，学生仍按全词表归一化。教师仍计算完整 logits |
| chat_rl | `--advantage center/grpo/rloo` | advantages.py。组内中心化、按总体标准差归一化或留一基线。只改变优势估计，保留原有在线策略更新 |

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
