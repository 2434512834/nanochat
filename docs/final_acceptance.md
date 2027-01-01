# nanochat 单卡最终工程验收（Run3）

## 当前判定

**完整验收未通过。** 原生锁定依赖下的 43,253,760 参数 BASE 完成 1,000 次真实 LCCC 单卡 BF16 更新，且独立完整 Validation/Test 评估完成。43M 双轨断点续训逐位比较失败；差异在故障注入前已经出现，尚不能单独归因于 checkpoint 加载。用户要求停止后，已终止全仓库回归和排队的严格续训、百万 Token 复验。未完成项目不计为通过。

本地源码基准为 `C:\Users\admin\Documents\ChatGPT\nanochat`。Run3 训练前冻结的本地 commit 为 `6e8ab1e40da1fa56bbc54e7e7d700d495aed92a4`，文件哈希见 [source_state.json](../outputs/final-acceptance/run3/source_state.json)。源码独立副本位于云端 `/hy-tmp/nanochat-run3-src`；未访问 GitHub。云端实测为 **单张 RTX 3090 24 GB**，而非 RTX 4060 Ti，不推断后者性能或显存。隔离环境 `/hy-tmp/nanochat-run3-env` 使用 Python 3.11.10、PyTorch **2.9.1+cu128**、Triton 3.5.1，未加载旧 Torch 兼容层。测试期额外安装了 `pytest-timeout==2.4.0`。详见 [environment.json](../outputs/final-acceptance/run3/environment.json)。

## 数据与训练

LCCC 源为 ModelScope `OmniData/LCCC` revision `f10e2a940db862dd744a4f92faa4c90f58f4c567`，单独下载的 `raw/LCCC-base-split.zip` SHA256 为 `f5203511cd8d6a608008af0aa290aa516d983abc16aa510471e3c4ee6bca7886`。准入后 Train **6,692,291**、Validation **19,986**、Test **9,971** 篇，本轮完整扫描无空白或非法文本、turn。转换与跨 split 去重见 [LCCC 历史报告](lccc_base_acceptance.md)，本轮身份和扫描见 [dataset_manifest.json](../outputs/final-acceptance/run3/dataset_manifest.json)。项目 Train-only tokenizer 快照 SHA256 `1cc33265e9b2c944cb4ad2e32e868fb6d58c098e71a37e742e2db8a0da86b7d6`、词表 16,384。

正式模型是 Dense MHA 8 层、宽 512、8 个 Q/KV head、head_dim 64、context 1024、独立文档 OBFD、BF16 SDPA、MuonAdamW、micro batch 4、global batch 4,096 Token、seed 42、warmup 40 步、warmdown 0.65、最终 LR 倍数 0.05。模型随机初始化。训练前冻结的 [42 项计划](../outputs/final-acceptance/run3/acceptance_plan.json) 记录了验收门槛。

| Run3 实测 | 结果 |
| --- | ---: |
| 优化器更新 | 1,000 / 1,000，事件步号连续 |
| 输入 / 有效监督 Token | 4,096,000 / 3,948,181 |
| 第 1 / 最后一步 Loss | 9.704659 / 5.303002 |
| 最后实际 LR 倍数 | 0.05 |
| 最后梯度范数 | 0.782323，有限 |
| 参数变化 L2 | 2,427.638；43,240,231 个元素改变 |
| 稳态输入吞吐 | 50,870 Token/s（989 步） |
| 峰值 CUDA allocated / reserved | 1,346.86 / 1,446 MiB |
| 完整 Validation | 19,986 篇，715,936 目标，BPB 2.617598 |
| 完整 Test | 9,971 篇，366,799 目标，BPB 2.611581 |

逐步指标与终点 checkpoint SHA256 见 [training_summary.json](../outputs/final-acceptance/run3/lccc-run3/06_base_training/training_summary.json)。Validation/Test 在退出训练进程后独立重载 checkpoint；BPB 的 `loss_nats_sum / scored_bytes / ln(2)` 已复核，详见 [Validation](../outputs/final-acceptance/run3/validation_metrics.json) 和 [Test](../outputs/final-acceptance/run3/test_metrics.json)。Test 仅用于终点评估。重复使用少量语料是工程验收，不代表大规模预训练或质量达标。

缓存热态的 1,024 篇真实 Train 文档有限对照中，FIFO 与 OBFD 各接受 38,869 个正文/监督 Token；OBFD padding 559，FIFO 609，OBFD/FIFO 中位吞吐比 **0.992845**。此样本未测得 OBFD 速度优势，见 [packing_comparison.json](../outputs/final-acceptance/run3/packing_comparison.json)。

## 实际失败和限制

1. **43M GPU 严格恢复失败。** 连续 100 步与第 50 步保存后强制退出、重启续到 100 步的对照，终点模型 58 个 Tensor 与优化器 11 个 Tensor 不同；模型最大绝对误差 0.65918、相对 L2 0.024934，Loader 最终状态相同。第 50 步中断前已有 58 个模型 Tensor 不同，首个 Loss 差异在第 23 步。因此当前发现的是双轨不可逐位复现，**没有隔离出恢复特有缺陷**。[比较证据](../outputs/final-acceptance/run3/lccc-run3/07_checkpoint_resume/trajectory/comparison.json) 保留原始失败。
2. **QSA BF16 定向回归失败。** 原生环境 80 passed、1 failed：`tests/test_qsa_backends.py::test_full_qsa_model[True-bfloat16-compact]` 的 embedding 梯度 1/4096 元素绝对差 0.002319，超过既定容差 0.002。FP32 诊断中 BF16 compact 对 BF16 reference 的梯度相对 L2 为 0.011785、方向余弦 0.999931；实验性 FP32 SDPA 未修复该差异，未放宽容差或断言。[定向测试日志](../outputs/final-acceptance/run3/run3-targeted-native.log) 与 [FP32 实验](../outputs/final-acceptance/run3/run3-qsa-fp32-experiment.json) 保留。
   QSA 历史配置指纹的明确回归在同一定向套件内通过，并保持真正配置不匹配的拒绝测试。
3. **检索与回归未完成。** 原有 1M 检索 0/3 不计通过。检索脚本使用固定与独立种子在 6.25%、50%、93.75% 深度放置键值；短上下文能力尚未建立。完整 pytest 共收集 6,844 项，运行到约 51% 时应用户要求停止，已有失败；没有最终 pass/fail/skip 统计，不能报告全量回归通过。部分日志保存在云端 `/hy-tmp/lccc-run3/14_regression/full.log`。
4. **严格续训与原生百万 Token 训练未运行。** 发现首轮 43M 对照未设置训练入口的 `NANOCHAT_STRICT_REPLAY=1`，新对照脚本已在本地和云端准备，但用户停止前尚未启动。16,384 词表长文档已完成 4,631,982 Token 的计数与缓存绑定测试（1 passed），但 8K 至 1M 的新完整损失更新、三次 1M 更新、checkpoint 恢复和额外检索未运行。

长文档为 ModelScope `common-pile/project_gutenberg_filtered` revision `0085662f59d69c7c54eb6051e9652c9322f84846` 的 Project Gutenberg ID 100 单篇《莎士比亚全集》，源许可标签 `Public Domain`，文本 SHA256 `40e61efb7fe4a9c74ef843fd900634e6e06e62e619cd0cca2bfccfbf85b616da`。本轮用**项目现有 tokenizer**实测 **4,631,982** 连续 Token，足够 1,048,576 输入及下一 Token 标签。历史 `docs/data_engineering.md` 的 1,024 词表探针不计入本轮 16,384 词表验收。新脚本固定 tokenizer 快照，token cache 绑定源 Parquet 和 tokenizer SHA256，并在完整上下文图上分块计算词表损失；实际更新结果因用户停止而未产生。

## 复现命令

原始语料、token cache 与权重均留在云端 `/hy-tmp`，不提交 Git。SSH 断开不影响 tmux `codex-work`。已完成训练与评估的只读复核：

```bash
cd /hy-tmp/nanochat-run3-src
python -m scripts.final_single_gpu_acceptance --python /hy-tmp/nanochat-run3-env/bin/python \
  --dataset /hy-tmp/lccc-derived-v1/lccc_base --tokenizer /hy-tmp/lccc-run1/tokenizer \
  --work /hy-tmp/lccc-run3 --stage base --stage evaluate --verify-existing
```

从新目录重新训练另传 `--plan /hy-tmp/run3-acceptance-plan.json` 并去掉 `--verify-existing`。本轮长文档单步命令（长度依次取 8192、32768、131072、524288、1048576）：

```bash
/hy-tmp/nanochat-run3-env/bin/python -m scripts.accept_real_long_context \
  --parquet /hy-tmp/gutenberg/train/gutenberg-100.parquet \
  --tokenizer-snapshot /hy-tmp/lccc-run1/tokenizer/tokenizer.json \
  --work /hy-tmp/lccc-run3/10_long_context/probe --length 1048576 --steps 1
/hy-tmp/nanochat-run3-env/bin/python -m scripts.accept_real_long_context \
  --parquet /hy-tmp/gutenberg/train/gutenberg-100.parquet \
  --tokenizer-snapshot /hy-tmp/lccc-run1/tokenizer/tokenizer.json \
  --work /hy-tmp/lccc-run3/10_long_context/probe --length 1048576 --steps 2 --resume
```

完整回归：`/hy-tmp/nanochat-run3-env/bin/python -m pytest -q --timeout=120`。其他阶段可用 `python -m scripts.final_single_gpu_acceptance --stage resume43|numerics|long|retrieval|regression` 独立运行；失败返回非零，`--continue-on-failure` 只用于继续收集独立失败。
