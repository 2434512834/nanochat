# 自回归实验精简与回归

## 修改前基线与验收计划

main 与 origin/main 均为 b694536219f6bd20b65bc541037a6080f365a6e1。工作区包含前几轮未提交的训练、评测代码、实验目录及本地结果。以当前内容为比较基线，保留历史权重和原始报告。已核对调用链、模型旁路、非 LLM 清单、测试及优化审计材料。云端 Ubuntu 22.04.3，A800 80GB PCIe 单卡，Python 3.11.10，PyTorch 2.9.1+cu128。修改前两端 nanochat/gpt.py SHA256 均为 c1f221c6cf491ee7405572fcad478f47d1b8b25cecd16e9b3ebbd2b5f3f5eae4。

- AR 训练与事件评测 → 额外读出 → 汇总。删除两种额外读出，保留普通 GPT、候选评分、修复、重放与数据划分校验。
- 风格 answer → 专用 KV 分支。删除该分支和专属基准，核对完整前向、请求隔离、长度边界、训练特征缓存及原生 KV。
- 共享 SH → 消融配方 → BASE 参数与配置绑定 → GPT Block → 参数统计、优化器、保存及恢复。将 FFN 追加投影与迭代移到独立实验，保留默认配置摘要，拒绝静默丢弃非默认旧字段。注意力输出门、初始化对照、证据学习和文字控制保留原有可选范围。
- 风险包括误改主干 RNG、旧配置被误读、丢失参数更新、缓存越界、残留已删除入口。计划在独立云端副本检查 CLI、CPU/CUDA 定向回归、训练中断恢复、A800.sh 冒烟和同输入数值对照。无多卡环境，不以单卡代替 NCCL 验收。

## 修改结果与兼容性

1. 删除 experiments/ar_lab/readout.py 的 Top-4 概率反馈和隐藏状态投影。experiment、events 的 run 和 evaluate 仅执行普通 GPT，summary、event_summary 只接受新协议，继续检查完整种子与步数、重复运行和结果一致性。历史三分支报告保留，需要先取出 baseline 行再与新结果比较。
2. 删除 experiments/text_skills/control/bench.py 及 text_control.answer 的 use_cache 路径。风格解码使用完整前向。保留训练特征缓存、原生 KV 与 Engine.rank_replies。更新实验说明及相应测试，覆盖原生因果性、分块、掩码、低分目标、重放与请求隔离。
3. nanochat/gpt.py 的 Block.forward、GPT.init_weights 及 model_stats.num_matmul_params 去除实验路径，独立的 experiments/text_lab/experiments/refinement.py 只供符号任务和规模估算使用。model_config、training_routes/architecture、model_scale、research_modules 和两份 JSON 配方同步去掉正式开关。更新 check_plans 及训练、恢复测试。
4. P2 兼容性风险为旧实验权重误当标准 GPT。parse_model_config 只接受旧字段的严格默认值，原模型摘要检查不变。非默认值明确拒绝，启用该实验的历史检查点仍需旧版运行环境。未发现新增 P0/P1，未改动历史权重。旧报告的命令仅反映当时版本。

## 云端验证

使用同一台 A800 的隔离副本 prune.xahcTa9k/src，上传的 22 个源码、配置和测试文件已校验传输包 SHA256。所有项目执行均在云端，未用 Windows 运行 Python。OMP_NUM_THREADS=1，TORCH_COMPILE_DISABLE=1，NANOCHAT_OFFLINE=1。

```bash
python -m pytest -q -rsf tests/test_ar_candidates.py tests/test_text_refinement.py tests/test_text_refine_entry.py tests/test_text_skills.py experiments/ar_lab/test_readout.py experiments/ar_lab/test_phrases.py experiments/text_skills/control/test_control.py tests/test_model_config.py tests/test_research_modules.py tests/test_gate_ablation.py tests/test_ffn_registry.py tests/test_text_route_init.py
python -m pytest -q -rsf tests/test_engine.py tests/test_kv_cache_gpt.py tests/test_continuous_batch.py tests/test_checkpoint_manager.py tests/test_base_four_step_resume.py tests/test_launch_text.py tests/test_reasoning_search.py tests/test_matrix_optimizer.py tests/test_text_lab_routes.py tests/test_evidence_training.py tests/test_text_evidence.py tests/test_recurrent_kv_stats.py
bash runs/A800.sh ablation runs/text_lab.json --only initialization --output "$CLEAN/grid" --execute
bash runs/A800.sh ablation runs/text_lab.json --only initialization --output "$CLEAN/grid" --resume-grid
```

首组 114 项通过，另有 9 个子测试。第二组 300 项通过。共 414 项，0 失败、0 跳过。五个 SH 入口通过 bash -n。A800.sh 单卡 BF16、SDPA、8 层、宽 256，合成分片。基线、scaled、identity 各训练 3 步，验证 BPB 分别为 1.884471、1.884474、1.884476，恢复检查成功。scripts.rank_replies 从基线第 3 步加载中文候选。首次 SSH 传参含非法代理字符，被分词器正确拒绝，改用显式 UTF-8 输入后通过。

### 九类历史风险

| 范围 | 检查与结果 |
|---|---|
| CUDA 异步与生命周期 | 实机单卡训练、重放与 CUDA Event 计时通过。未专项验证多流或图捕获 |
| 数值 | FP32 同输入对比与 BF16 训练通过，未覆盖全精度组合 |
| 训练状态 | BASE 更新、中断续训、失败保留已提交步通过。未重跑完整后训练及零监督专项 |
| 生成边界 | 长度、候选非法值、首答保留及分块测试通过 |
| KV 与引擎 | 原生 KV、连续批处理和风格请求隔离通过，未复测全部外部内核 |
| 检查点 | 默认摘要、旧字段、篡改拒绝、完整恢复与优化器状态比较通过 |
| 数据与分词器 | 事件留出对、改写与固定分词器重放通过，未改通用发布流程 |
| 分布式与优化器 | 单卡优化器更新和状态通过，未改通信代码，未跑多卡 NCCL |
| 性能与维护 | 检索已删入口、参数预算和 A/B 对照完成，未做生产规模压测 |

### 数值与性能

固定种子 303，4 层宽 256，GQA、SwiGLU，FP32、数学 SDPA，批量 2、序列 128。12 步对照先比较树结构，元数据逐项相等，张量 rtol=atol=0。核对每步损失和梯度范数、末步梯度、参数、优化器状态、CUDA RNG、配置和前 8 个位置 logits，249 个叶项一致。首末步损失 6.238911 和 6.479417，末步裁剪前范数 1.003759，输出层权重变化 L2 为 8.733528。随机输入仅检测一致性。

独立测速按旧、新、新、旧顺序，每次预热 12 步再测 100 步。平均值如下，CPU 为进程时间与墙钟时间之比，GPU 为 nvidia-smi 在窗口内的采样均值。随机输入每个位置都有监督。

| 指标 | 旧 | 新 |
|---|---:|---:|
| 有效 token/s | 8862 | 8957 |
| CUDA Event 秒 | 2.889 | 2.858 |
| 峰值分配字节 | 126167552 | 126167552 |
| CPU | 99.94% | 99.95% |
| GPU | 32.09% | 32.72% |
| 末步损失 | 6.721910 | 6.721910 |
| 末步梯度范数 | 1.007011 | 1.007011 |
| 输出层权重变化 L2 | 14.725030 | 14.725030 |

吞吐均值约 +1.07%，计时约 -1.05%，显存不变。每版只有两次采样，结果有重叠，不主张稳定提速。

按 ar_candidates.md 复跑水果和中文事件，水果第 240 步自由生成与评分均为 118/120。事件双次重放以及与原报告普通 GPT 的 9 行对照均通过，除计时外一致。原问自由、评分、仅修复为 244、292、292，改写为 99、224、216，各 360 次。另完成独立 binding 每组 2 步，18 个配置预览、6 个规模估算。短测不能证明开放域质量变化。

## 结论

**PASS WITH LIMITATIONS**。未做全仓、WSL、多卡、正式规模长训或全部推理后端验收。使用新配方时请新建输出目录。
