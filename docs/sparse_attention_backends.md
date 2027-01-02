# 稀疏 Attention 后端

QSA 与 DSA 使用独立参数选择后端。未指定时，新 QSA 训练选用 Compact，
新 DSA 训练选用 Compact。`--attention-backend` 仍负责普通稠密 Attention，
`--full-sequence-backend` 负责整序列执行策略，不表示 QSA/DSA 算子类型。

| 路线 | 参数 | 后端 | 用途 |
| --- | --- | --- | --- |
| QSA | `--qsa-attention-backend=reference` | Reference | 正确性参考 |
| QSA | `--qsa-attention-backend=compact` | Compact | 通用后备实现，新的默认值 |
| QSA | `--qsa-attention-backend=triton` | Triton | 低显存实验分支，要求安装 Triton |
| DSA | `--dsa-backend=compact` | Compact | 通用选中键 gather，新的默认值 |
| DSA | `--dsa-backend=indexed` | Indexed | CUDA BF16 实验分支，受硬件、形状和执行模式限制 |
| QSA 推理 | `--qsa-attention-backend=flashinfer` | FlashInfer | 待正向验收的推理实验分支 |

训练 CLI 只接受 Reference、Compact 和 Triton。Chat CLI、HTTP 服务和推理 benchmark
可显式选择 FlashInfer。该后端要求 CUDA、BF16、eval、关闭梯度及允许非确定性算子。
未安装兼容扩展时，显式选择 FlashInfer 会立即报错。训练路径无需该依赖。

QSA checkpoint 必须显式保存 `qsa_attention_backend`。缺少该字段或使用废弃名称时，
加载会报错。DSA BASE 续训从 `training_policy.dsa_backend` 读取后端，只认可
`compact` 和 `indexed`。整序列策略单独保存在 `full_sequence_backend`。
GDN+QSA 的 `attention_readout_stride` 不能超过模型深度，确保模型至少构建一个 QSA 层。

## MoBA 与 NSA 的索引读出

MoBA 按查询头选择历史块，再将当前块的因果前缀纳入一次 softmax。NSA 按 KV 组共享选块，
其压缩、选块和局部窗口仍分别归一化。Triton 读出在前向只读取选中的 KV，在反向对共享 KV
以 FP32 累积梯度。路由分数仍在查询和压缩块之间计算。文档打包沿用现有文档掩码，
连续序列的索引读出直接按位置约束因果边界。

NVIDIA SM80+ 的 BF16 或 FP32 路径在查询至少 1,024 token、每个查询的槽位至多 256 且
不超过 KV 长度八分之一时自动选用 Triton。CPU、短分块、单 token 解码、较宽选块及确定性训练
使用参考路径。训练入口默认块预算为 128。需要实测稀疏读出时，可在固定模型的对照实验中
使用 `--sparse-budget 4`，块大小默认 16。块预算改变模型可见的上下文，基准两边须采用相同值。

实现参考 [Moonshot MoBA](https://github.com/MoonshotAI/MoBA/blob/master/moba/moba_efficient.py)、
[DeepSeek NSA](https://arxiv.org/abs/2502.11089) 和
[Tilde Research 的 NSA 内核](https://github.com/tilde-research/nsa-release)。

## 训练、推理和缓存开关

| 职责 | 参数与调用路径 |
| --- | --- |
| 模型结构和数学语义 | 深度、宽度、FFN、MoE、MTP、Attention 布局、QSA 预算和 tie 策略保存在 GPTConfig，决定投影、权重布局或可见键选择 |
| 训练计算和显存 | `--qsa-attention-backend`、`--qsa-index-backend`、`--qsa-streaming-topk`、`--qsa-selected-backward`、`--qsa-compact-indices`、`--qsa-index-reuse` 和 `--qsa-index-tile` 保留。它们分别控制 readout、选键、Top-K 合并、选中分数反向、索引类型、同一次 forward 的复用和分块大小 |
| 训练执行 | BF16/FP32、Torch Compile、CUDA Graph、激活重计算和梯度累积继续由训练入口和 GPU Profile 管理；Muon/AdamW、学习率和裁剪由优化器配置管理；DDP/FSDP/EP 使用分布式配置 |
| 推理计算 | `--qsa-attention-backend=flashinfer` 仅覆盖当前推理模型的 readout。推理权重驻留、QKV 预打包和 Prefill 分块仍由推理入口独立配置 |
| 推理缓存 | `--qsa-paged-cache` / `--no-qsa-paged-cache` 控制推理阶段的 KV、QSA 索引和 GDN 状态存储。Prefix Cache 和服务缓存字节预算继续使用现有开关 |
| 采样及评估 | Temperature、Top-K、Top-P、Seed 与生成长度仍由生成入口管理。BASE 预览、SFT ChatCORE、RL rollout 和 RL 评估分别使用自己的缓存开关 |
| 公共运行时 | `--qsa-dynamic-rope` 保留训练和推理两侧用途。完整训练序列和缓存推理均可能增长旋转表；现有训练预扩容、容量及 CUDA Stream 约束继续执行 |

分页默认关闭。训练入口移除了原模型架构参数 `--qsa-paged-cache`。只需为某个训练内的
无梯度阶段启用分页时，使用对应开关及其 `--no-` 形式：

| 入口 | 开关 |
| --- | --- |
| BASE 文本预览 | `--sample-qsa-paged-cache` |
| SFT ChatCORE | `--chatcore-qsa-paged-cache` |
| Chat RL rollout | `--rollout-qsa-paged-cache` |
| Chat RL 评估 | `--eval-qsa-paged-cache` |

通用 CPT、蒸馏、DPO 和 RLVR 的训练权重使用同一配置校验。RLVR 本地和远程 rollout
保留原有整前缀生成策略，没有新增分页开关或更换后端。Chat RL 单独上报生成、训练
前反向、优化器和整周期的 wall time。分页仅可用于相同后端和精度的缓存生成，保持
rollout 与策略重计算的后端一致。

```bash
python -m scripts.chat_cli -i base -g my-qsa --qsa-paged-cache -p '解释一下梯度累积'
python -m scripts.chat_serve --source base --model-tag my-qsa --no-qsa-paged-cache
python -m scripts.chat_cli -i base -g my-qsa --qsa-attention-backend=flashinfer -p '你好'
```

### Checkpoint 与运行时选项

Checkpoint 使用模型配置 v3，并绑定训练 QSA 后端。分页与推理 FlashInfer 由运行时显式选择。
模型配置 v1、v2 在加载时会被拒绝。

恢复训练时，生成阶段沿用已保存的分页开关。训练的梯度 forward 无分页缓存。推理临时覆盖
QSA 运行设置后，运行上下文限制回到训练长度。

### RTX 3090 前后对照

`scripts/bench_qsa_runtime.py` 对相同模型、随机种子、BF16 输入和优化器做三轮重复，分别
记录训练阶段、缓存 Prefill/Decode、TTFT/TPOT、缓存字节和固定长度 rollout。该 rollout
用于隔离生成耗时，不包含奖励计算或参数更新；它与训练吞吐分开报告。

RTX 3090、512 token、训练 batch 2 的三轮中位数如下。Compact 的 Loss 约为 2.05802，
梯度范数约为 0.39250，前后读数一致。Triton 的 Loss 从 2.05836 变为 2.05924，
梯度范数从 0.61327 变为 0.64167。Triton 反向使用非确定性原子累加，正确性另由
Reference 对照测试按原容差检查。

| 指标 | Compact 重构前 → 后 | Triton 重构前 → 后 |
| --- | ---: | ---: |
| 训练 tokens/s | 5,098 → 4,666 | 5,084 → 5,056 |
| 训练 step，ms | 200.86 → 219.47 | 201.40 → 202.57 |
| 训练峰值显存，MiB | 220.20 → 220.20 | 146.29 → 146.29 |
| 分页 Decode tokens/s | 95.7 → 94.0 | 101.5 → 100.6 |
| 分页 TTFT，ms | 39.94 → 39.84 | 38.72 → 39.10 |

重构后，同一 512 token 请求的缓存占用从普通缓存的 211,972 字节降到分页的
195,588 字节，下降约 7.7%。分页与普通缓存的贪心输出完全一致。Compact 训练在
这次短基准中实测下降约 8.5%，三轮顺序样本不足以定位原因与波动范围。
这些结果不支持训练加速结论。

云端扩大回归为 286 通过、5 个 SFT 进程用例默认跳过。最终代码定向回归 83 通过。
由重构前源码生成的 v2 checkpoint 可以在新版 Chat CLI 分别开启、关闭分页，两个
JSON 输出逐字节一致。真实 CUDA 加载显式选择 FlashInfer 时，缺少依赖得到预期错误；
当前环境未安装该扩展，FlashInfer 正向执行未验收。

## A100/A800 待执行的性能验收

仓库目前连接的是 RTX 3090（SM86），因此不能据此选定 SM80 最优布局，
也不能删除尚未完成 SM80 验收的 Triton 块布局或 DSA Indexed 计算路径。
在 A100/A800 上用相同环境执行：

```bash
PYTHONPATH=. python -m scripts.accept_sparse_backends_sm80 \
  --shape 512:4 --shape 2048:2 --shape 8192:1 \
  --warmup 2 --steps 3 --repeats 3 \
  --output outputs/sparse-sm80-single.json

PYTHONPATH=. torchrun --standalone --nproc-per-node=2 \
  -m scripts.accept_sparse_backends_sm80 \
  --shape 512:4 --shape 2048:2 --shape 8192:1 \
  --warmup 2 --steps 3 --repeats 3 \
  --output outputs/sparse-sm80-ddp.json
```

脚本固定模型、输入、BF16、优化器和随机种子，分别记录前向与梯度相对 L2
误差、Loss、每次重复的 step 时间和 tokens/s，以及 GPU 峰值显存；
结果包含三次预热后重复的中位数。8,192 token 形状检查长序列训练稳定性。
单卡与 DDP 需分别验收。脚本要求 A100/A800 SM80；开发机可用
`--allow-non-sm80-smoke` 做非资格性运行。
现有 BASE 策略禁止 DSA Indexed 与 DDP 组合，脚本在该组合下记录
`blocked_by_base_train_ddp_policy`，不将实验 Kernel 的可能运行视为生产兼容。

## 本次重构结论

- QSA 根据显式配置执行 Reference、Compact、Triton 或 FlashInfer。
  Legacy 的自动分派与历史后端别名已删除。
- Triton 的逐 token 和块索引布局共用 `qsa_triton._qsa_indexed` 前向及反向 Kernel。
  验收脚本在内存中指定块布局，用于 SM80 对照实验。
- DSA Compact 通过选中键 gather 与 SDPA 实现通用训练和推理。
  Indexed 使用专门的 Triton 选键与注意力反向，受 SM80/SM89、形状、
  非确定性 BF16 和单卡 BASE 策略限制。两者覆盖范围尚不等价，未删除 Indexed。
- `scripts/bench_qsa.py` 运行块布局实验，SM80 验收脚本同时量测两种 Triton 布局。

此前版本在 RTX 3090 上以 512 token、batch 1、一次预热及三次重复
完成了脚本冒烟测试。相对 Reference 的 QSA 前向/梯度相对 L2：Compact
约 `8.0e-5 / 4.6e-5`，Triton 与块布局约 `9.5e-5 / 4.4e-5`。
单步中位数分别约 144.94、121.51、122.34、121.47 ms；这些数值包含
完整小模型更新，不可用于选择 A100/A800 后端。DSA Compact 为 18.73 ms；
Indexed 在 SM86 上明确标记 `unsupported_hardware`。原始三次重复记录在
`outputs/final-acceptance/run4-3090/sparse-smoke-final.json`。
3090 定向回归为 72 passed、13 skipped；历史配置、缓存和训练模式回归为
53 passed、3 skipped，日志分别保存在同目录的
`sparse-refactor-final-tests.log` 和 `sparse-compat-tests.log`。
