# MiniMind-3 64M 对照训练

对照固定在 MiniMind 默认分支 `6c774d8`、nanochat 默认分支 `489e145` 和本次修复。Dense 模型从随机权重训练，使用 8 层、768 维、头维度 96、8 个查询头、4 个 KV 头、SwiGLU 2432 维、6400 词表和共享嵌入，共 63,897,600 个参数。Base 使用 340 个训练位置并预留 768 个 RoPE 位置供 SFT 使用。[MiniMind 模型配置](https://huggingface.co/jingyaogong/minimind-3/blob/f92512d4cd6142fa9acc0d6022375049a8974bf6/config.json)

设定 `MINIMIND_ARCHITECTURE=minimind3` 可启动独立的 63,912,192 参数 Dense 对照，默认采用以 `-minimind3` 结尾的模型标签。它使用带权重的 RMSNorm（epsilon `1e-6`）、RoPE 前的 Q/K 归一化、标准方向的 RoPE（base `1e6`、容量 32,768），并直接投影原始 logits。训练和推理仍各自执行运行时长度策略。此前的 `plain` 配方沿用原有 checkpoint 和模型标签。对照锁定模型前向方程和主结构，数据、优化器和训练调度使用下文的 Nanochat 配方。[固定版本的 MiniMind 源码](https://github.com/jingyaogong/minimind/blob/6c774d8/model/model_minimind.py)

| 审计项 | MiniMind 默认分支 | nanochat 对照流程 |
|---|---|---|
| 语料 | 官方小包和全量数据 | 分开下载，核对发布大小和 SHA-256 |
| 分词器 | 自带 6400 BPE | 从语料训练 6400 BPE，在同一组文本核对可逆性和词元开销 |
| SFT | 普通对话、推理和工具数据混用 | 统一进入 Parquet 和原有 SFT，按类型统计实际监督位置 |
| 优化器和轮数 | Zero 对照使用小包各一轮 | Zero 使用 Base AdamW 一轮和 SFT Muon + AdamW 一轮。Full 默认保留两轮 Base 和两次有限 SFT 遍历 |
| 工具和自适应思考 | 原生模板支持工具调用和可切换思考 | 训练推理文本和工具轨迹；对话评测核对工具 JSON、工具结果和停止行为 |
| LoRA、CISPO、HF 权重导出、OpenAI API | MiniMind 有独立入口 | 仍是两仓库的默认入口差异 |

## 1. 准入与分词器

在 WSL 或 Linux 仓库根目录运行。Zero 使用独立工作目录，小包可以是已校验的本地平铺文件，也可以采用下载器的 `base/minimind`、`sft/minimind` 目录布局。两处同时存在时逐一核对官方大小和 SHA-256。复用 Parquet 时核对原件、转换器、分区和 Parquet 哈希。

```bash
source .venv/bin/activate
python -m scripts.minimind_train all outputs/minimind-dataset outputs/minimind-zero zero
python -m scripts.minimind_train all outputs/minimind-dataset outputs/minimind-zero zero --resume
```

工作目录中的 `workflow.json` 绑定 profile、模型标签和检查点根目录。恢复会检查已经发布的 `final` 权重，跳过已完成的阶段，并从未完成阶段的提交点继续。可用 `MINIMIND_DEVICE_TYPE=cpu` 进行入口验证。需要 Zero 官方比较时在恢复命令上加 `--evaluate`，并设置 `MINIMIND_OFFICIAL_DIR` 和 `MINIMIND_ZERO_WEIGHTS` 指向已下载的官方配置、词表和 Zero 权重。

以下分段示例使用 Full 语料。

```bash
source .venv/bin/activate
work=outputs/nanochat-minimind/full
raw=data-local/minimind/dataset
revision=f92512d4cd6142fa9acc0d6022375049a8974bf6
mkdir -p "$work"
curl -fsSL "https://huggingface.co/jingyaogong/minimind-3/resolve/$revision/tokenizer.json" \
  -o "$work/minimind-tokenizer.json"
python -m scripts.prepare_minimind "$raw/pretrain_t2t.jsonl" --output "$work/base"
python -m scripts.tok_train --dataset-path "$work/base" --vocab-size 6400 \
  --max-chars 128000000 --output-dir "$work/tokenizer"
python -m scripts.minimind_tokenizer_audit --tokenizer-dir "$work/tokenizer" \
  --validation-data "$work/base" --official-tokenizer "$work/minimind-tokenizer.json" \
  --output "$work/tokenizer-audit.json"
```

需要重新下载时用 `python -m scripts.fetch_training_corpora RAW_ROOT --profile minimind-mini` 或 `minimind-full`。该命令把 Base 和 SFT 原文件放在 `base/minimind` 和 `sft/minimind`。分词器对照依赖 `tokenizers`，分别报告中文、英文、数字、代码、工具 JSON、Unicode 和 Base 留出文本。若某类文本的词元开销偏高，核对采样流字符占比。更换分词器后用新目录重建 SFT 数据和检查点。

## 2. Base 和 SFT

```bash
export MINIMIND_PROFILE=full
export MINIMIND_TAG=minimind-full-64m
python -m scripts.minimind_train base "$work" --device-type=cuda --attention-backend=sdpa
python -m scripts.prepare_minimind "$raw/sft_t2t.jsonl" --output "$work/sft" \
  --tokenizer-dir "$work/tokenizer" --context 768
python -m scripts.minimind_train sft "$work" --device-type=cuda --attention-backend=sdpa
python -m scripts.minimind_train sft-second "$work" --device-type=cuda --attention-backend=sdpa
```

Base 根据有限打包流规划更新数，在训练终点执行留出验证并发布符合条件的最终检查点。默认批量下，Base AdamW 的有效峰值约为 0.0005。SFT 每阶段完整遍历一次，保持原生 Muon，共享嵌入峰值为 0.00001。

单独恢复阶段时，继续使用原 profile 和模型标签。

```bash
python -m scripts.minimind_train base "$work" --resume --device-type=cuda --attention-backend=sdpa
python -m scripts.minimind_train sft "$work" --resume --device-type=cuda --attention-backend=sdpa
```

需要逐位检查 CUDA 断点回放时，首次训练和恢复均设置 `NANOCHAT_STRICT_REPLAY=1`。SFT 使用 eager 模型和 eager 优化器更新，并从 checkpoint 继承验证预算和间隔。

### 注意力后端实测

RTX 4060 Ti、BF16、MiniMind-3 Dense、每批 2 行 × 340 位置，预热 4 次并测量 12 次 AdamW 更新。测试使用固定生成的 token，文档隔离组每行分成两个文档。耗时为单次完整更新的 CUDA 事件中位数。

| 后端 | 连续输入 | 文档隔离 | 文档隔离观察到的内核 |
| --- | ---: | ---: | --- |
| `sdpa-math` | 41.91 ms | 39.11 ms | Math |
| `sdpa-auto` | 36.98 ms | 37.26 ms | Math |
| `sdpa-flash` | 34.16 ms | 不支持 | 无 |
| `fa2` | 37.51 ms | 40.66 ms | FlashAttention 2 变长内核 |

连续输入下 `sdpa-auto` 观察到 Torch FlashAttention。文档隔离下 `fa2` 峰值分配为约 1,110 MiB，`sdpa-auto` 为约 1,206 MiB。短程结果对应上表的形状及设备。

```bash
python -m scripts.bench_attention_updates gqa-4 --minimind3 --length 340 --batch-size 2 --warmup 4 --steps 12 --dense sdpa-auto
python -m scripts.bench_attention_updates gqa-4 --minimind3 --length 340 --batch-size 2 --warmup 4 --steps 12 --dense fa2 --packed-documents
```

纯对话可保留完整的回复前缀。单轮推理超长时可在原文句子边界缩短过程，保留原始最终答案和结束标记。工具数据仍要求动作、观察和最终回复都完整；带有说明文字的动作保留原说明。查看 `sft/coverage.json` 中的裁剪、保留行、监督位置和分区冲突，再核对训练日志里的实际使用情况。

## 3. 同题评测

在评测环境安装 `transformers>=4.57,<5` 和 `lm-eval[hf]`。传入检查点目录与其 `labels.json` 中的 `final.step`。先加 `--limit 5` 验证入口，完整跑分时移除该参数。

```bash
python -m scripts.minimind_eval "$ckpt" --step "$step" --output "$work/benchmark.json"
python -m scripts.minimind_eval "$ckpt" --step "$step" --output "$work/dialogue.json" \
  --dialogue eval/fixtures/minimind_dialogue.jsonl
```

七组选择题由同一个 lm-eval harness 出题和评分，输出会核对题目 ID 与文档哈希。对话用例覆盖中文、代码、推理、多轮、工具与停止行为。记录每项差距、对应的失败样本和最小修复，修改后沿用同一组题、上下文限制与产出预算验证。
