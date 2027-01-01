# 中文 BPE 分词器修复与单卡验收

以本地提交 `a114a2ce655ca2db4122d221258ce119fec0047f` 为修复前基线；云端只接收本地改动进行测试，不取 GitHub 源码。本轮没有大规模语料或模型训练。原始结果见 [验收 JSON](https://github.com/2434512834/nanochat/blob/9400dae039eddcc4ddcac80f4716dc0f5982553a/docs/tokenizer_zh_acceptance_actual.json) 和 [五组对照 JSON](https://github.com/2434512834/nanochat/blob/9400dae039eddcc4ddcac80f4716dc0f5982553a/docs/tokenizer_zh_modes_actual.json)。

## 根因与修复

默认 BPE 的 `SPLIT_PATTERN` 允许连续汉字在一个正则片段内合并。这是无词界约束的 BPE 的正常行为；在重复 100 次的受控语料上，`我爱吃苹果` 会成为一个 token。直接改动旧正则会改变全部已发布快照的编码，因此保留默认 BPE 和旧 Jieba v1 原路径。新训练的 `--jieba` 使用快照中明确标记的 `jieba-0.42.1-default-no-hmm-script-v2`：先按 Jieba 默认词典、`HMM=False` 确定词界，再将每个词内的汉字、其他字母与组合标记、数字、标点、符号、空格和 CRLF/LF/CR 分成连续片段。片段串接等于原文；训练与编码共用同一拆分函数，BPE 不会跨片段合并。

Jieba 和 regex 被固定为 `0.42.1`、`2025.9.1` 并写入 `pyproject.toml` 与 `uv.lock`。运行时校验 Jieba 默认词典 SHA256 `7197c3211ddd98962b036cdf40324d1ea2bfaa12bd028e68faa70111a88e12a8`。旧 Jieba v1 快照仍走旧编码路径；新 v2 快照在 regex 版本不符时拒绝加载。缺少 Jieba 会明确提示安装依赖。原测试不再以 `importorskip` 静默跳过。

`id_to_token()` 和 `visualize_tokenization()` 现在读取 `decode_single_token_bytes()`：完整 UTF-8 显示字符，不完整字节显示为 `\xNN`，真实 U+FFFD 仍显示 `�`。整句与流式解码接口不变。Jieba 的进程局部 `RLock` 不可序列化是单步训练暴露出的额外缺陷；工作进程现在从已固定的默认词典重建分词器，模型实际训练路径通过。

`NANOCHAT_TOKENIZER_DIR` 可为新 BASE 训练明确指定非默认词表目录，离线预检使用同一路径。`eval/tok_eval.py --tokenizer-dir ... --only-ours` 在离线环境加载所选快照并打印绝对路径、SHA256、模式和实际词表大小。Checkpoint 继续绑定快照 SHA256，不会自动替换旧模型的 token ID 映射。旧目录若与新训练策略不一致，`tok_train` 明确拒绝复用并要求新目录。

采样报告现包含实际文档、字符、UTF-8 字节、汉字总数和不同汉字数，沿用来源、域、语言占比与 Train 分片指纹；验证分片不参加分词器训练。词表报告包含目标与实际大小、单 token 汉字覆盖、不完整 UTF-8 token 比例、token 字节长度分布及小语料大词表风险提示。20,000 字符的目录实验目标 8,192，实际仅 3,706，风险提示为真。

## 实测

云端为单张 RTX 3090、Torch `2.4.0+cu121`。安装 Jieba 前原三组测试是 **139 通过、1 跳过**；最终原测试与新增中文测试合计 **167 通过、0 失败、0 跳过**。`uv lock --check --offline` 退出码 0。一次真实 CUDA BF16、SDPA、128 Token BASE 更新通过，loss `8.216833`，模型 581,632 参数，显存峰值 allocated/reserved `271.83/282.00 MiB`。该 checkpoint 绑定的 tokenizer SHA256 与自定义目录评估输出同为 `21dcf49315af4614cdaba2cda95080ff6da54d53437ebd51af082fbeb7977325`。

受控相同语料对照，目标词表 600：默认 BPE 的实际词表 279、结果 `我爱吃苹果`；新 Jieba+BPE 的实际词表 276、结果 `我｜爱｜吃｜苹果`，两者均无损还原。下表使用相同的 ModelScope LCCC Train 采样：3,254 篇、250,000 字符（其中 135,137 个汉字），种子 42；独立人工标注的 11 句见 `data/tokenizer_zh_gold.json`。词界只统计相邻两个汉字间的位置；拆字率统计汉字 UTF-8 内部存在 token 边界的比例。

| 组 | 模式 | 实际/目标词表 | 词界 P/R/F1 | 跨词合并率 | 汉字内拆分率 | 整词单 token | token/汉字 | UTF-8 字节/token |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 默认 BPE | 8,192/8,192 | .500/1.000/.667 | .000 | .000 | .700 | .815 | 3.174 |
| B | Jieba v2+BPE | 8,192/8,192 | .634/1.000/.776 | .000 | .000 | .800 | .679 | 3.640 |
| C | 默认 BPE | 20,826/32,768 | .553/1.000/.712 | .000 | .000 | .750 | .753 | 3.370 |
| D | Jieba v2+BPE | 13,224/32,768 | .667/1.000/.800 | .000 | .000 | .800 | .654 | 3.740 |
| E | Unicode Character | 3,222/32,768 | .388/1.000/.559 | .000 | .000 | .400 | 1.000 | 2.703 |

五组无损还原率均为 1.000。短句循环测得编码速度 A/B/C/D/E 分别约为 137/8.6/128/11.4/322 万 token/s；Jieba 模式有明显 CPU 开销。C、D、E **没有达到目标词表大小**，不能据此声称在相同的 32,768 实际容量下取得质量优势。完整编码、解码速度及计数在原始 JSON 中。

## 复现命令与使用建议

在云端 `/hy-tmp/nanochat` 执行，Torch 2.4 环境需包含仓库内兼容层：

```bash
export PYTHONPATH=/hy-tmp/nanochat/scripts/cloud_torch24_compat:/hy-tmp:.
export NANOCHAT_OFFLINE=1
uv lock --check --offline
python -m pytest -q tests/test_tokenizer.py tests/test_tok_train_provenance.py tests/test_bench_tokenizer_zh.py tests/test_tokenizer_chinese.py tests/test_bench_tokenizer_zh_modes.py
python -m scripts.bench_tokenizer_zh_modes --dataset-path /hy-tmp/lccc-derived-v1/lccc_base --output /hy-tmp/new-tokenizer-comparison.json --max-chars 250000 --doc-cap 512 --seed 42 --speed-repeats 200
python -m scripts.tok_train --dataset-path /hy-tmp/training-upgrade/lccc-small-v1 --output-dir /hy-tmp/new-zh-tokenizer --max-chars 20000 --doc-cap 512 --vocab-size 8192 --jieba
python -m eval.tok_eval --dataset-path /hy-tmp/training-upgrade/lccc-small-v1 --tokenizer-dir /hy-tmp/new-zh-tokenizer --only-ours
```

单步 BASE CUDA 验证使用上述新词表和已有的 LCCC 小样本，下面的目录参数应指向新的空目录：

```bash
export NANOCHAT_BASE_DIR=/hy-tmp/new-tok-base-smoke
export NANOCHAT_TOKENIZER_DIR=/hy-tmp/new-zh-tokenizer
python -m scripts.base_train \
  --dataset-path /hy-tmp/training-upgrade/lccc-small-v1 \
  --device-type=cuda --training-mode=single --compute-dtype=bfloat16 \
  --attention-backend=sdpa --depth=2 --aspect-ratio=32 --head-dim=64 \
  --attention=mha --text-profile=plain --max-seq-len=128 --ffn-align=64 \
  --device-batch-size=1 --total-batch-size=128 --num-iterations=1 \
  --model-tag=tokenizer-path-smoke --model-seed=42 --data-shuffle-seed=42 \
  --eval-every=-1 --eval-tokens=0 --core-metric-every=-1 --sample-every=-1 \
  --save-every=1 --cuda-graph=off --compile-projection=off \
  --compile-rmsnorm=off --tune-gemm=off --grouped-gemm=off \
  --moe-fusion=off --fused-ce=off
```

正式训练应先明确 Train 的中文来源占比与独立验证集，优先用 `--jieba` 和新的 `--output-dir` 试训 8K 词表，并检查实际词表、汉字覆盖与速度；若目标是 32K，需先增加有授权的多样化 Train 语料，确认实际词表确已填满。训练 BASE 时设置 `NANOCHAT_TOKENIZER_DIR` 指向新目录，并保留 checkpoint 的 SHA256 绑定；旧模型继续使用原快照。本文的词界结果来自小规模人工标注，不代表大规模语言模型质量。


## 本地第 10 项复验

本轮取自已转换的 LCCC Train，种子 42。共同采样流包含 210,569 篇、12,000,000 字符，其中 6,575,345 个汉字，占 54.79%，共有 5,113 个不同汉字。独立人工标注 17 例，采样训练窗口中整句及子串命中为零。相同模式和容量的五组旧新快照 SHA-256 均相等。

| 组 | 模式 | 实际／目标 | UTF-8 字节／Token | Token／字符 | 词界 P／R／F1 | 汉字单 Token 覆盖 | 无损还原 |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| A | Byte BPE | 8192／8192 | 2.3280 | 1.1386 | .3946／.9865／.5637 | 82.87% | 100% |
| B | Jieba+BPE | 8192／8192 | 2.6269 | 1.0090 | .4568／1.0000／.6271 | 90.06% | 100% |
| C | Byte BPE | 32768／32768 | 2.6113 | 1.0151 | .4398／.9865／.6083 | 90.61% | 100% |
| D | Jieba+BPE | 32768／32768 | 2.8947 | .9157 | .5522／1.0000／.7115 | 90.61% | 100% |
| E | Unicode Character | 5622／32768 | 2.2798 | 1.1627 | .3663／1.0000／.5362 | 91.16% | 100% |

汉字单 Token 覆盖以独立示例中的不同汉字为分母。词界 P/R/F1 只统计相邻汉字的间隙。字符模式由 256 个字节位置、9 个特殊项和观察到的 5,357 个非 ASCII Unicode 标量组成，填充率为 17.16%。等容量的 C、D 两组中，Jieba 版的每 Token 字节数高 10.86%，整词单 Token 比例从 35.19% 升至 59.26%。Jieba 在本机短句测试中的编码吞吐量低于 Byte BPE。

示例「北京大学与中国科学院共同举办冬季论坛。」的 Byte BPE 32k 结果为「北京｜大学｜与｜中｜国｜科｜学院｜共同｜举｜办｜冬季｜论｜坛｜。」。Jieba+BPE 32k 的结果为「北京｜大学｜与｜中｜国｜科学｜院｜共同｜举办｜冬季｜论坛｜。」。人工把机构名标为词汇单位，训练得到的合并表仍可能保留多个子词。

[专项台账与正式配置](tokenizer_audit.md) · [逐例 Token ID、训练及编解码速度](../outputs/tokenizer_audit/wsl.MXk9Ss/five-arms.json) · [历史词表 ID 对照](../outputs/tokenizer_audit/wsl.MXk9Ss/probe-summary.json)
