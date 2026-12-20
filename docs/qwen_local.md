# Qwen3 本地训练与量化

在仓库根目录的 WSL Linux 中运行。测试机器为 RTX 4060 Ti 16 GB，使用单卡，模型和分词器从本地 Hugging Face 缓存加载。测试环境包含 torch 2.11.0+cu126、triton 3.6.0、transformers 4.57.6、bitsandbytes 0.49.2、peft 0.18.1、accelerate 1.12.0。GGUF 转换另需 sentencepiece 和 llama.cpp 的转换脚本、llama-quantize、llama-simple。

## 一键回归

在 WSL 仓库根目录启动。先准备装有项目依赖和 pytest 的原生 Python 环境。真实模型阶段还需要 Qwen 环境中的 pytest、CUDA、bitsandbytes、PEFT、本地 Qwen3-0.6B 权重及 LCCC 数据。两个环境可以使用不同的解释器。以下路径按本机示例设置。

```bash
NATIVE="$HOME/.venvs/nanochat-fa2-cu128/bin/python"
QWEN="$HOME/.local/share/qwen3-fixed/qvenv/bin/python"
DATA=/mnt/d/LLM数据集/LCCC-base-split
RUN=$(mktemp -d)
export OMP_NUM_THREADS=2

# 常规回归，无需下载模型
"$NATIVE" -m scripts.qwen_regression --output "$RUN/native"

# 加入真实 Qwen 和 FA3。没有缓存的 FA3 内核时可省略 --fa3。
"$QWEN" -m scripts.qwen_regression --native-python "$NATIVE" --data "$DATA" \
  --fa3 --output "$RUN/live"

# 长跑会占用较长 GPU 时间。第二轮可额外指定 --baseline 上次长跑的目录。
"$QWEN" -m scripts.qwen_regression --native-python "$NATIVE" --data "$DATA" \
  --long --output "$RUN/long"
```

每次使用新的输出子目录。阶段独立执行，某一阶段失败会继续其余阶段。任何请求的阶段有失败、跳过或未执行有效用例时，入口返回非零。查看 `summary.md`、`summary.json`、各阶段的日志和 JUnit XML。测试期间不要编辑运行副本的源文件，RL 入口会核对源码归档。常规回归是定向子集，全仓库测试仍需另外运行。

- 常规回归检查权重完整性、恢复、空奖励和离线预检等。FA3 阶段在同一进程中依次测试设备别名和清空函数缓存后的重载。通用 CPT、DPO、KD 接口按实际约定断言，缺少分词器方法会直接报失败。
- 真实模型阶段用 `LCCC-base_test.json` 的前 128 个窗口测 PPL，用 `LCCC-base_valid.json` 生成长文检索样本。固定种子 582901 的 96 题按原顺序每批 8 条，最多生成 18 个 token。忽略两侧空白和一个末尾中文句号。加法末尾数字命中单独计数，不能替代严格作答。混合精度差值仅在模型版本和数据指纹一致时计算。
- 静态图与相同布局的逐步计算、缓存重置、GRPO 断点回放和损坏检测属于必过条件。静态与动态生成差异、批量首选 token 变化、PPL、题目得分和长跑数值漂移是观测指标，没有硬编码质量阈值。默认 64 次短请求、3 步 GRPO，另在 512、8192、16384、32768 token 检查 3 个插入位置。
- `--long` 还需 `LCCC-base_train.json`，将连续请求增加至 10000 次、GRPO 增加至 100 步，并顺序运行 BF16、FP8 各 5000 步和 NF4、FP4 各 1000 步。训练使用 `--benchmark`，只保留指标。基线读取各 `run模式/metrics-0.jsonl`，对比完整逐步记录并标记首次差异。请确保基线数据、模型与训练配置相同。

## 通用数据接口和教师生成

使用 Qwen3 分词器时，`encode_row` 在 CPT 文档开头使用 `<|endoftext|>`，重叠部分只提供上下文。DPO 与蒸馏使用关闭思考的聊天模板，只监督最后一条回复及其 EOS。超长样本和含特殊控制符的回复会报错。上述验证覆盖样本编码，完整训练请使用下方的 Qwen 训练入口。

可用本地原始快照生成蒸馏数据。沿用上面的环境变量，将 `SNAPSHOT` 指向实际快照目录。每条记录包含问题、完整回复和教师标识。输出文件必须尚不存在。

```bash
printf '%s\n' '{"prompt":"中国首都是哪里？只写地名。"}' > "$RUN/prompts.jsonl"
"$QWEN" -m scripts.kd_generate --source "$SNAPSHOT" --source-step 0 \
  --prompts "$RUN/prompts.jsonl" --output "$RUN/teacher.jsonl" --device cuda
```

## 训练

```bash
source ~/.local/share/qwen3-fixed/qvenv/bin/activate
export HF_HUB_OFFLINE=1
DATA=/mnt/d/LLM数据集/LCCC-base-split
python -m scripts.base_train --qwen --mode fp8 --triton-cast --data "$DATA" \
  --train-batches 1000 --steps 1000 --save-every 500 --output outputs/qwen_plus/new-run
python -m scripts.base_train --qwen --mode fp8 --triton-cast --data "$DATA" \
  --train-batches 1000 --steps 1100 --resume outputs/qwen_plus/new-run/step-1000 \
  --output outputs/qwen_plus/continuation
python -m scripts.base_train --qwen --mode nf4 --data "$DATA" --steps 3 --output outputs/qwen_plus/lora-new
python -m scripts.qwen_grpo --steps 2 --output outputs/qwen_plus/policy-new
```

把 --qwen 放在第一个参数位置。支持 bf16、fp8 全参数更新和 nf4、fp4 的 QLoRA。--model 可指定本地 HF 目录，默认为 Qwen/Qwen3-0.6B。输入为 LCCC-base_train.json 与 LCCC-base_valid.json，顶层为数组，每条对话为字符串数组。每步取一个 128 token 窗口。默认循环 100 个窗口，正式训练建议增加 --train-batches，避免反复拟合同一小段语料。验证固定为 64 段，PPL 计入对话边界。每次启动使用新的输出目录，--steps 是累计步数。

全量检查点含 HF 权重、分词器、nanochat_qwen.json 与 training.pt，后者存放优化器、各进程的 PyTorch 随机状态和步数。QLoRA 和 GRPO 保存适配器，恢复需要同一基础模型。新预训练检查点校验训练及验证 token 指纹。早期测试产物没有指纹。恢复时保持基础模型、精度模式、数据配置、进程数和每进程批量一致。要精确复现，也应使用相同硬件和转换内核。

### GRPO 采样与恢复

同组所有奖励相等时跳过更新。日志中的 `skipped_groups` 和 `skip_rate` 从训练开始累计，含恢复前的采样。默认先尝试 `max(128, 12 × 剩余步数)` 组，有有效更新但未完成目标时将本次预算加倍一次。若需严格控制成本，用 `--max-attempts N` 限制本次启动能尝试的组数。恢复时从保存的下一组开始，预算重新计算。

预算耗尽时程序报错并打印恢复路径。即使设为 `--save-every 0`，也会保存当前进度。如果同一步的定期检查点已存在且之后又跳过若干组，请从 `recovery/step-N` 恢复，以保留最新随机状态。使用新的输出目录，保持每个进程的样本数和进程数不变。

只设置 `HF_HUB_OFFLINE=1` 时，FA3 也会直接加载本地缓存。要让整个项目离线运行，设置 `NANOCHAT_OFFLINE=1`。

### 在线 logits 蒸馏

在已有 Qwen 训练命令中增加 `--kd-teacher`，传入本地可加载、词表与学生相同的完整 HF 模型。教师冻结，按下一个 token 对齐 LCCC 的 128 token 窗口。该入口使用即时执行，不能与 `--cuda-graph` 合用。默认不启用蒸馏。

```bash
"$QWEN" -m scripts.qwen_train --data "$DATA" --mode fp8 --output "$RUN/kd" \
  --kd-teacher Qwen/Qwen3-0.6B --steps 100 --train-batches 100 \
  --kd-warmup 10 --kd-lr 1e-5 --kd-temperature 2 --kd-weight 0.5
```

日志记录未乘温度平方的 KL、交叉熵 ce、梯度裁剪前范数 norm 和实际学习率 lr。师生模型标识相同或 KL 不超过 0.01 时，预热前的学习率上限为 1e-6。其余情况上限随 KL 线性增加，始终不超过指定学习率。预热步数为 0 可关闭预热。KD 指标非有限，或损失、范数超过滑动均值的 10 倍时，更新前停止。计算阈值时损失均值下限为 0.01，范数均值下限为 1。续训时保持 KD 参数一致，检查点包含滑动均值。

## 多进程和断点续训

以下命令需要两张可见的 NVIDIA GPU。每个进程使用一张卡和一份完整模型。预训练按 rank 划分批次，每步消费 128 × batch-size × 进程数个 token。GRPO 在所有进程上对同一道题采样，汇总奖励后再计算组内优势。只有 rank 0 写入检查点。多节点运行需要各进程访问相同的路径。

```bash
python -m torch.distributed.run --standalone --nproc-per-node=2 -m scripts.base_train \
  --qwen --mode bf16 --data "$DATA" --batch-size 2 --train-batches 1000 \
  --steps 50 --save-every 25 --output outputs/qwen_plus/ddp
python -m torch.distributed.run --standalone --nproc-per-node=2 -m scripts.qwen_grpo \
  --samples-per-rank 4 --steps 2 --output outputs/qwen_plus/ddp-grpo
python -m scripts.qwen_ddp_check
```

最后一条为双进程 CPU/Gloo 测试，使用随机初始化的小型 Qwen3，比对权重、优化器、随机状态和逐步指标。在本机仅能验证单卡与 CPU 多进程，尚未实测双卡 NCCL。

GRPO 的一个 step 包含一次有效采样组和两次策略更新。全组同分时跳过，记录下个题号以便恢复。默认每步保存，--save-every 0 仅保存最后一步。恢复时指定新的输出目录。旧版仅有权重的 GRPO 目录可推理，缺少优化器和采样进度，不能精确续训。

```bash
python -m scripts.qwen_grpo --steps 3 --resume outputs/qwen_plus/policy-new/step-1 \
  --output outputs/qwen_plus/policy-resumed
python -m scripts.chat_cli --qwen outputs/qwen_plus/policy-resumed -t 0 -m 64 -p 中国的首都是哪里？
python -m scripts.chat_cli --qwen outputs/qwen_plus/long --step 1000
```

## 加载和性能

checkpoint_manager.build_model 与 load_model_from_dir 识别本地 Qwen HF 目录、适配器和包含 step-N 的训练目录。后者省略 step 时默认取编号最大的可识别目录。返回 HF 模型、HF 分词器和元数据，使用 model.generate 生成。不会将 Qwen 的注意力结构或分词规则转换为 nanochat GPT。chat_cli 的 --qwen 支持交互和单次回答，不执行工具。

单卡 BF16 或 FP8 训练可加 --cuda-graph，从第 4 步起复用固定形状的前向与反向计算图。优化器、有限性检查和梯度裁剪保留在图外。该选项不与 --compile-cast、QLoRA 或分布式训练混用。--benchmark 禁止保存模型，仅用于测速。

在 RTX 4060 Ti 上，初始 Qwen3-0.6B 每步 128 tokens，各测 50 步，前 10 步预热。BF16 从 992 提升到 1545 token/s，Triton FP8 从 552 提升到 944 token/s。相同精度开关计算图的 50 步损失与梯度范数记录完全一致。这些是回归测试期间的单次测量，其他进程可能影响吞吐。

## 推理优化与完整性检查

在 WSL 的 Qwen 环境里执行。以下命令中的 MODEL 要指向本地完整模型目录，也可换成包含多个 step-N 的训练目录。

```bash
MODEL=$(echo ~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca)
python -m scripts.chat_cli --qwen "$MODEL" --qwen-precision auto --qwen-graph -t 0 -m 128
python -m scripts.chat_cli --qwen "$MODEL" --qwen-precision fp8-row -t 0 -p '中国的首都是哪里？'
python -m scripts.chat_cli --qwen "$MODEL" --qwen-precision fp8-row --qwen-keep-bf16 edges -t 0 -p '中国的首都是哪里？'
python -m scripts.chat_cli --qwen "$MODEL" --qwen-precision fp4 --qwen-keep-bf16 attention-edges -t 0 -p '中国的首都是哪里？'
python -m scripts.qwen_quant_check fp4 --keep-bf16 attention-edges --data "$DATA" --output outputs/qwen_plus/independent
python -m scripts.qwen_inference_check --data "$DATA" --output inference-results.json
python -m scripts.qwen_quant_check fp8 --data "$DATA" --output outputs/qwen_plus/independent
```

- 默认 checkpoint 遵循保存的模式。完整 FP8 模型在聊天时一次性打包权重，--no-resident-weights 可切回动态转换。只转换独立推理副本，训练和适配器不会复用这些打包权重。
- auto 默认在 CUDA 上选 BF16，--qwen-priority memory 在 SM89 及以上使用 FP8，其他支持 BF16 的 CUDA 设备使用 INT8。这是静态选择规则，加载阶段仍需容纳原始模型。CPU 使用 FP32，适配器保留原模式。
- fp8-row 使用逐行激活和逐输出通道权重缩放。int8 使用逐通道权重量化，单行解码调用 ATen 的 INT8 内核，多行预填充反量化后使用矩阵乘法。与 bitsandbytes INT8 的算法不同。
- --qwen-graph 适用于 CUDA 单条贪心解码、完整模型和全注意力。首次捕获有开销，适合重复请求。每次预填充前重置静态 KV，超过已有容量时重新捕获。静态缓存和动态缓存下的数值变化可能改变生成。--inference-context-len 会限制提示词与输出预算的总长度。
- 新检查点在原子发布前记录文件 SHA256、检查点标识及步数。旧版缺少文件摘要时只能核对现有步数和元数据。自动选择时对不完整的候选目录记录警告并回退，指定单个损坏检查点时直接报错。请保留原始目录内容，不要向检查点目录追加文件。
- LCCC 默认校验读到的记录。预训练和量化检查支持 --validate-all 扫描完整文件。PPL 按有效预测位置加权。独立执行量化检查会即时构建 BF16 对照，不读取之前的 hidden.pt 或 grad.pt。

### 混合精度推理

`--qwen-keep-bf16 auto --qwen-max-error 0.10` 使用首轮模板输入的前 512 个 token 校准一次。以相同的输入激活分别计算 BF16 和量化投影，输出相对 L2 误差超过阈值的投影保留 BF16。阈值越低，通常保留的投影越多。JSON 输出中的 protected_projections 列出保留项。校准需要额外显存，局部误差下降不保证整体 PPL 或答题得分改善。

```bash
"$QWEN" -m scripts.qwen_quant_check nf4 --keep-bf16 auto --max-error 0.10 \
  --data "$DATA" --output "$RUN/quant"
```

独立检查用训练集校准、验证集测 PPL。一键回归使用验证集校准、测试集测 PPL，保存 calibration-*.json。汇总报告按相同模型版本和语料指纹比较 BF16 与未保护配置，出现退化会提示。压力测试逐次核对缓存结果，首尾已分配显存增长超过 8 MiB 会失败，保留显存和非活动分割块增长超过该值会提示。长训练回归检查零梯度和前 10 步之后的范数突增。

完整模型的 `fp8-row`、`nf4`、`fp4` 可选 `--qwen-keep-bf16 edges`，保留首尾各两个 Transformer 块的 BF16 权重。`attention-edges` 还保留全部注意力投影。默认 `none`。4 位推理依赖 bitsandbytes，使用常规解码，加载时需能容纳完整模型。上述选项仅影响推理副本，不改变 QLoRA 训练或适配器。

独立量化检查使用 `--keep-bf16`，混合精度的文件名带策略后缀。本地 Qwen3-0.6B 在 64 个 LCCC 验证窗口上，FP4 选择 attention-edges 后 PPL 从 821.55 降至 774.61，FP8-row 选择 edges 后从 758.66 降至 747.36。中文多轮 v2 开发集按模型自身历史、贪心生成最多 16 tokens，分别从 22/84 提至 40/84、50/84 提至 53/84。这些样本参与了策略选择，其他数据集不一定改善。混合精度会增加权重显存占用。

### 复测结果

下表为 RTX 4060 Ti 上单条 128-token 输入、24-token 贪心生成，预热后三次的中位数，包含预填充，排除首次图捕获。显存为常规路径推理峰值，不含初始加载转换。批量变化是 64 个窗口单独预测与每批 8 个窗口时首选 token 不同的次数。

| 模式 | 常规 token/s | CUDA Graph token/s | 常规显存 MiB | 批量变化 |
|---|---:|---:|---:|---:|
| BF16 | 52.61 | 122.03 | 1162 | 3 |
| 动态 FP8 | 13.83 | 30.34 | 1206 | 13 |
| 打包 FP8 | 21.45 | 97.28 | 787 | 13 |
| 逐行 FP8 | 21.06 | 81.37 | 810 | 0 |
| INT8 | 38.51 | 56.23 | 833 | 1 |

五种模式下，图重放与相同静态缓存的普通执行输出一致，切换请求与新建缓存的输出也一致。只有 BF16 在该样例中与动态缓存生成结果完全相同。结果仅代表本机样本，不能推断所有任务的生成质量。

## GGUF

```bash
LLAMA=$(echo ~/.cache/uv/sdists-v9/pypi/llama-cpp-python/0.3.30/*/src/vendor/llama.cpp)
BIN=/tmp/nanochat-qwen-gg
cmake -S "$LLAMA" -B "$BIN" -G Ninja -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_EXAMPLES=ON -DLLAMA_BUILD_SERVER=OFF
cmake --build "$BIN" --target llama-quantize llama-simple -j 6
PYTHONPATH=~/.cache/uv/archive-v0/1_-XxTVVqQFKcRwk python -m scripts.qwen_gguf \
  ~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca \
  outputs/qwen_plus/gguf-new --llama-src "$LLAMA" --bin "$BIN/bin"
```

上述缓存路径仅对应本机。若环境已有 sentencepiece，可省略 PYTHONPATH。输入需为完整 HF 权重。Q4_K_M 为混合位宽量化，Q8_0 为块量化。两份成品来自原始模型，均已实际执行中文生成。

## 本轮验证

- 1000 步稳定性测试使用 100 段训练数据，初始 PPL 767.16，结束 427.74。测试曾启用编译转换并出现 Dynamo 重编译上限警告。训练期间同时有其他任务，吞吐不用于对照。
- 从该检查点单独恢复，每组 40 步，前 10 步预热。原始转换为 562.95 token/s，直接 FP32 转 FP8 的 Triton 内核为 627.83 token/s，两组逐步指标文件完全相同。验证 PPL 从 429.92 升至 474.23，需警惕过拟合。编译转换为 519.02 token/s，舍入和标准路径不同。--compile-cast 仅用于实验。
- --triton-cast 需要 NVIDIA SM89 或更新架构。保留常规转换为默认值。首次 Triton 版本的 FP16 中间舍入问题已修复，以 direct.log 为准。
- Transformers 对本地重新保存的 tokenizer 给出正则表达式警告。本轮对照训练和验证样本的 token ID 与原模型一致。
- 结果在 outputs/qwen_plus 下。long、direct、eager、compiled 的 JSONL 记录损失和裁剪前梯度范数。已清理对照组临时权重，保留 long/step-1000。policy 目录存放最终 GRPO 适配器和样本。
