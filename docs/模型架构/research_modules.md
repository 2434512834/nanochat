# nanochat 模块化研究指南

[通用文字实验指南](../数据与中文能力/text_lab.md) 提供 FFN 迭代、深度初始化、注意力输出门、证据监督及独立配对评测的复现命令。

先固定数据、词表、训练预算与评测集。用 [六个模块的 BASE 配方](../../runs/research_modules.json) 选择主干，再用 [阶段清单](../../runs/training_cycle.example.json) 选择训练流程。推理策略、服务调度和评测单独运行，复用同一份检查点。实验设置不会自动成为正式训练默认值。

## 第一次实验

在云端 Linux 仓库根目录使用项目虚拟环境。预览无需实际训练，执行需要准备好 `data/base` 对应的分片和 `NANOCHAT_BASE_DIR` 下的分词器。词表预估默认 32768，使用其他词表时在副本的顶层写入实际 `vocab_size`，执行时会校验。

```bash
export NANOCHAT_TRAIN_PYTHON="$PWD/.venv/bin/python"
bash runs/ampere.sh a800 ablation runs/research_modules.json --only ffn --output outputs/research-ffn --estimate
bash runs/ampere.sh a800 ablation runs/research_modules.json --only ffn --output outputs/research-ffn --execute
# 若需中断恢复或重新核验已完成结果，保持配方、过滤条件、路径和卡型不变
bash runs/ampere.sh a800 ablation runs/research_modules.json --only ffn --output outputs/research-ffn --resume-grid
```

- 不指定执行模式时只打印计划。首次执行用新目录。限制每次训练步数可加 `--chunk-steps 10`，后续用 `--resume-grid` 接续。
- 支持重复 `--only`。只选 FFN 时共 12 个任务，包含每个种子的基线。省略过滤条件得到 3 个种子 × 17 个配置，每个配置 100 步。A100、3090、4060_full 和 4060 的 `ablation` 子命令复用相同的计划器。不同显卡仍需按实际显存设置批次。
- 在 `summary.json` 中查看 `module_deltas`。每个种子以候选值减去基线值，BPB 越低越好。同步看总参数、活跃矩阵参数、估算 FLOPs 和有效监督量。稀疏和循环层的 FLOPs 是近似值，实际吞吐和显存需另测。

## 六个训练模块

| `--only` | 配方内的选择 | 对照时需要固定的条件 |
| --- | --- | --- |
| `attention` | GQA-2 基线、稠密 MHA、纯 GDN、DSA、MLA、GDN+QSA 混合 | 层数、头维、窗口和序列长度。混合示例每四层含一层 QSA |
| `ffn` | ReLU²、SwiGLU、GEGLU、SiTU | 示例设置 1152 与 768 的中间宽度，分别对应两次和三次投影，匹配矩阵参数量 |
| `residual` | 标准连接、学习门、跨层间隔、深度注意力 | 深度和 FFN。门控诊断只对实际有门的配置启用 |
| `position` | 原生 RoPE、独立高基数、部分旋转、YaRN | 示例只在原生 MHA/GQA 比较。保持训练长度相同，区分频率缩放与缓存容量 |
| `experts` | 稠密模型、4 专家 top-2 路由及负载均衡 | 记录专家宽度、总参数和活跃参数。路由偏置与均衡损失择一，不能同时启用 |
| `optimizer` | 矩阵 Muon 加其他参数 AdamW、全参数 AdamW | 固定初始化、调度与数据。研究配方显式用矩阵学习率 0.001 和零衰减，独立调参时应另建实验 |

配方中的 `base` 放各组共享参数。每个模块都要给出 `baseline`。新变体整组替换该模块的参数，其他模块保持基线。例如从 DSA 切到 MHA 时，不沿用 DSA 的 top-k。过滤两个模块得到两组独立对照。研究交互效应时，把一个变量固定到基线，再对另一模块做同样的实验。

[计划器](../../scripts/research_modules.py) 在训练前检查字段归属、无效组合、重复的实际窗口或缩放、模型配置和优化器约束。[执行器](../../scripts/scaling_law.py) 把计划与检查点、数据签名、分词器、最终评测口径、文档隔离策略及实际衰减核对。不同结构引起有效衰减变化时会阻止合并比较。

扩展 FFN 时在 [FFN 注册表](../../nanochat/ffn.py) 中添加纯函数和投影类型，单输入用 `value`，双输入用 `gate, value`。名称写入检查点，已有名称的数学定义需保持稳定。为新模块补充稠密和分组路径、梯度、重载及不支持组合的测试。新增注意力要同步处理 [层选择](../../nanochat/attention/__init__.py)、模型配置、初始化、KV 或递归状态和参数统计。

## 训练阶段与长上下文

[阶段指南](../训练方法/training_cycle.md) 说明了 BASE、CPT、SFT、蒸馏、RLVR 和 DPO 的数据格式、前序检查点与评测门槛。可以从同一父检查点分别运行后训练阶段。BASE 续训核对矩阵优化器，SFT 继承来源设置。旧检查点默认使用原有的 Muon 混合方案。其余阶段按各自优化器实现执行。

位置配置示例为 `--position='{"base":1000000,"partial_rotary_factor":0.5,"initial_max_position":4096}'`。只改基数或比例时只传对应字段。YaRN 使用 `--rope-mode=yarn --rope-factor=2`。缓存按配置上限增长，固定形状训练会在编译前预分配。扩大缓存上限不会修改检查点获准的推理长度。旧检查点没有 `position` 字段时保留原有配置摘要与容量规则。

在有 BF16 和 PyTorch FlashAttention 支持的云卡上可独立执行原生长度检查。输出文件必须是新路径。每个长度重新初始化单层、64 维、128 词表的小模型。输入是一条随机序列，所有位置都有监督，执行全因果注意力、反向、梯度裁剪和 AdamW 更新。

```bash
TORCHDYNAMO_DISABLE=1 .venv/bin/python -m scripts.probe_native_context \
  --device cuda --lengths 12288 131072 1048576 --output context-report.jsonl
```

在 BASE 配方中从头训练 12K，可把 `max-seq-len`、`total-batch-size`、`eval-tokens` 同设为 12288，`device-batch-size` 设为 1。128K 和 1M 同理，但务必先确认显存、验证集容量及单个文档的长度分布。对有跨文档注意力许可的连续流才使用 `independent-documents=false`、`reset-document-positions=false`、`attention-backend=fa2-torch` 与全窗口。独立文档保留隔离设置，选择兼容后端。多个短文拼满窗口不能证明长文理解能力。

已有短模型可参考 [分阶段扩窗](../../runs/context_curriculum.example.json) 和 [百万长度示例](../../runs/context_million.json)。正式放行前用 [长文评测](../../eval/context_curriculum.py) 检查检索、理解、有效长度和短文回退，保留独立验证集。

## 推理、服务与评测

```bash
# SOURCE 和 STEP 指向已训练的原生聊天检查点目录与步数
NANOCHAT_ATTENTION_BACKEND=sdpa .venv/bin/python -m scripts.reasoning_search \
  --source-dir "$SOURCE" --source-step "$STEP" --device cuda \
  --prompt '请计算 18 加 24，只输出数字。' --routing fixed --candidates 3 \
  --refinements 2 --refinement-source best --ranking vote --verification arithmetic \
  --budget 192 --early-stop --patience 1
```

- 同一个检查点可分别切换固定或自适应路由、候选数、投票、首条、末条、验证器排序、算术检查、共识和提前停止。迭代使用上一版或最佳草稿再次生成，属于文本层循环。保持候选池一致时可固定种子，使用 `--refinement-source latest --no-early-stop`，核对输出中的候选序列。
- 用 `scripts.reward_train` 训练独立的 pair 或 outcome 评分头。采用 `--ranking verifier --verifier-head head.pt --verifier-budget 1024` 时会核对来源与提示词重叠，生成和评分分别计数。验证器预算耗尽时查看 `stop_reason`。用 `--dev` 配独立 `--calibration` 评估，禁止把答案送入候选生成。
- [服务入口](../../scripts/chat_serve.py) 支持 `--continuous-batch-size 4 --prefill-chunk-size 512`。省略分块大小时整段预填充。非末块不会采样，连续批处理按兼容的缓存位置调度。每个请求仍按最大长度预留 KV。纯 GDN 的逐 token KV 为零，递归状态仍占空间。
- [中文专项评测](../训练方法/capability_training.md) 覆盖组合泛化、事实一致性、纠错和实体绑定。结合 `scripts.reasoning_search`、`eval.context_curriculum` 和 [固定对照矩阵](../../eval/eval_matrix.py) 评估推理、长文、工具调用与出错后恢复。先在开发集选择配置，留出测试集只用于最终确认。

## 外部注意力内核

在独立的云端 Linux 目录运行以下检查。先为当前 PyTorch 和 GPU 安装兼容的 `flash-attn`，并将 FA3 预置在对应 kernels 客户端的缓存里。A800 使用 `kernels-community/flash-attn3`。以同一虚拟环境执行下列命令，确保预置和使用的版本一致。只在允许联网下载时执行第一条。

```bash
python -c 'from kernels import install_kernel; from nanochat.offline import fa3_selector; repo="kernels-community/flash-attn3"; print(install_kernel(repo, **fa3_selector(repo)))'
NANOCHAT_OFFLINE=1 python -m scripts.verify_flash --backend fa2 --output verified-fa2.json
NANOCHAT_OFFLINE=1 python -m scripts.verify_flash --backend fa3 --output verified-fa3.json
NANOCHAT_OFFLINE=1 TORCHDYNAMO_DISABLE=1 python -m scripts.bench_flash_pair --rounds 24 --output speed.jsonl
```

使用新的输出文件名。测速要求两套外部内核都通过显式预检，`fa3_speedup_pct` 正数代表 FA3 更快。独立文档打包时 FA2 有专用变长路径，FA3 选择下的文档掩码仍走分段 SDPA。无掩码测速不能直接用于推断打包训练的吞吐。

实测范围和限制见 [云端验证记录](../../实验报告/模型与能力验证/research_modules_validation.md) 和 [外部内核及评测复验](../../实验报告/训练性能与显存/flash_validation.md)。
