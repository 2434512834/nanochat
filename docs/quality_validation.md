# 训练、蒸馏与文字任务回归

## 基线和计划

基线为 main 与 origin/main 的 b694536219f6bd20b65bc541037a6080f365a6e1 加现有未提交修改和上轮精简。保留既有工作、权重和报告。沿用上轮审计规范及调用链清单。云端使用独立副本 quality.y0IM2uZZ/src，Ubuntu 22.04、A800 80GB 单卡、Python 3.11.10、Torch 2.9.1+cu128。修改前核对 12 个主要调用链文件的 SHA256 前 16 位。

1. distill_train/CPT → stage_train → objective、TeacherMixture、KD → 加权累积与验证。避免无监督窗口、零权重支路的非有限值污染和无效词表投影。核对掩码、梯度、优化器与恢复契约。
2. rank_replies → rank → score_pairs → GPT 与 KVCache。实验性请求内前缀复用，核对最后一个提示词、结束符、长度、缓存隔离和精度，拒绝不支持的输入。交替测速决定是否保留。
3. reasoning_search → search → 验证与重写。只反馈公开错误类型，检查预算、错误共识与改对改错数。paired_eval → 采集与配对评分。核对终止事件、协议、同题增退及分题族回退，防止总分掩盖退化。
4. 在云端跑真实蒸馏、推理及小型评测，比较精度、耗时、显存。单卡短测不能证明长期泛化或多卡正确性。

## 已测范围与选择

测试中本地 HEAD 与 origin/main 变为 bb75b86，本轮未执行提交或推送。第一轮 17 个本地与远端文件按相同顺序计算 SHA256 清单，清单摘要同为 `510e939a99913dec191e7bb70e8c0af5e70c6cf408ccb369796d21d640abc5d5`。最后的改动另列。

### 训练和蒸馏

在 scripts/distill_train 和 CPT 的原生 logits 蒸馏中可追加 `--kd-active-only`。教师和学生仍读取完整上下文，仅对有标签的位置做词表投影。单教师和多教师共用 project_positions，混合概率仍使用同一温度。保留 forward、reverse 和 topk 三种目标。纯软目标跳过无用交叉熵，独立损失函数在硬目标权重为 100% 时隔离无效教师值。正式 CLI 仍要求软目标权重大于零。stage_train 和 evaluate_stage 明确拒绝无有效监督的窗口。旧配置默认完整投影，恢复时不能切换投影方式。

云端使用已有 6 层宽 768、词表 512 的同一原生模型的第 600 步学生与第 1200 步教师，FP32、SDPA、AdamW，4 步，每步累积 2 条，每 2 步保存。训练样本为合成中文任务。该实验验证训练路径，不能证明从大型教师迁移知识。

```bash
python -m scripts.distill_train --source-dir "$SOURCE" --source-step 600 \
  --teacher-dir "$SOURCE" --teacher-step 1200 --output-dir "$OUT" \
  --train "$TRAIN" --validation "$DEV" --device cuda --max-seq-len 512 \
  --steps 4 --accumulation-steps 2 --save-every 2 --attention-backend sdpa \
  --lr 0.00001 --data-guard reject --kd-active-only
```

| 路径 | 初始验证损失 | 第 4 步验证损失 |
|---|---:|---:|
| 逐位置完整投影 | 0.83789966 | 0.82659437 |
| 仅监督位置 | 0.83790016 | 0.82657763 |

两条路径末步权重最大绝对差 1.43e-6，不能跨路径承诺逐位复现。同路径第 2 到第 4 步有 55 个权重张量变化，整体更新 L2 为 0.0178816。重复第 2 至 4 步验证时，先独立校验两次发布各自的 checkpoint_id 与元数据匹配，再按 rtol=atol=0 比较其余状态。模型包 58 个叶项和优化器包 863 个叶项完全相同，包含恢复状态。跨设置恢复被拒绝。

另用 4 层宽 256、词表 32768 的 FP32 随机小模型做独立前后向对照。批次 1、长度 1024、末 64 个位置监督。预热 4 次，按 ABBA 交错 4 轮，以 CUDA Event 中位数计时，含反向与裁剪，不含优化器更新。

| 指标 | 完整投影 | 仅监督位置 |
|---|---:|---:|
| 分配峰值 MiB | 847.29 | 401.78 |
| 耗时 ms | 27.09 | 26.36 |
| 有效监督 token/s | 2363 | 2428 |
| 损失 | 5.197432 | 5.197432 |
| 梯度范数 | 0.999989 | 0.999989 |
| 进程 CPU 占用 | 100.61% | 100.93% |

峰值减少 52.6%，耗时减少 2.7%。GPU 利用率未采集。收益与提示占比和词表大小有关。

### 推理与纠错

`scripts.rank_replies --batch-size 8 --reuse-prefix` 和 `Engine.rank_replies(..., batch_size=8, reuse_prefix=True)` 仅在一次调用中复用相同前缀。最后一个提示词仍参与首个回答 token 的预测。结束符和原上下文检查保留，分支使用独立缓存。不同提示词请求复用会报错，不写聊天缓存。默认关闭。

真实 1200 步 BF16 学生，8 个候选各 31 token，批次 8。每种输入各预热，比对后交替 6 次，CUDA 同步后的端到端中位耗时。基准为 experiments.ar_lab.bench.compare，重复数 1、10、20、34。

| 提示长度 | 原合批 ms | 复用 ms | 原峰值 MiB | 复用峰值 MiB |
|---|---:|---:|---:|---:|
| 62 | 4.91 | 11.85 | 188.06 | 182.41 |
| 575 | 7.87 | 12.18 | 285.34 | 241.51 |
| 1145 | 14.21 | 14.65 | 396.71 | 308.54 |
| 1943 | 22.09 | 13.53 | 554.01 | 399.95 |

长提示这组耗时减少 38.8%，峰值减少 27.8%。短提示和串行评分不宜启用。4 种长度与 3 种批次下首选均与串行一致，部分次序不同，最大绝对对数概率差约 0.548。精确比较保留默认路径。已用脚本实际加载检查点并完成评分。

reasoning.answer_verification 扩展明确的中文整数算式，仍拒绝含歧义、除零与非整除。search 区分格式和运算错误，仅反馈错误类型，不向模型注入答案。reasoning_search.evaluate 报告首答正确、改对、改错和放弃数。受控解码测试通过，未证明真实模型自我纠错率提高。

### 泛化及能力评测

`python -m scripts.paired_eval score --suite "$SUITE" --answers "$NEW" --baseline "$OLD" --fail-on-regression` 按题号逐题配对。新采集记录终止原因，仅 EOS 可得分。旧文件仍可单独评分，不允许混合终止协议。任一题族的单题正确数或双题全对数净下降时，先输出报告再退出 1。合成 5 个题族共 20 题，种子 95073，每题上限 24 token。真实检查点对照为 0/20，不能据此认定质量达标。

取件码交换试验只在训练集对部分改写交换证据与标签，开发与测试文件逐字节未变。第一轮 4 步训练两组权重完全相同。追加 64 条绑定样本对照，16 条被替换，普通和交换两组分别从第 1200 步同一起点做 16 步应答交叉熵微调。留出种子 26018、24 组，关闭工具，贪心生成，最多 16 token。所有回答正常结束。

| 方案 | 单跳 | 单跳改写 | 两跳 | 两跳改写 | 总正确 | 双问全对 |
|---|---:|---:|---:|---:|---:|---:|
| 初始 | 41 | 38 | 28 | 26 | 133/192 | 41/96 |
| 普通微调 | 40 | 38 | 30 | 28 | 136/192 | 43/96 |
| 交换取件码 | 40 | 38 | 29 | 26 | 133/192 | 41/96 |

普通微调相对初始改对 4、改错 1。交换方案相对普通微调改对 2、改错 5，验证损失 0.11645 高于 0.10307。样本少，未推广权重。已撤回本轮数据增强，data/capability_tasks.py 恢复至实测前文件，摘要 02c5dbaf307d7e691ae076c6219c94931e86bfd78b40f296dbb2083fda479008。

## 回归与风险记录

第一轮测试均在同一云端隔离目录，OMP_NUM_THREADS=1，TORCH_COMPILE_DISABLE=1。以下三组分别 152、20、246 项通过，合计 418 项，0 失败、0 跳过，不另计子测试。数字对应当时的快照。

```bash
python -m pytest -q -rsf tests/test_training_routes.py tests/test_stage_training.py tests/test_stage_prefetch.py tests/test_ar_candidates.py tests/test_reasoning_search.py tests/test_text_skills.py tests/test_evidence_training.py tests/test_chat_cli.py tests/test_qwen_regression.py experiments/text_lab/benchmark/test_bench.py data/tests/test_capability_tasks.py
python -m pytest -q -rsf tests/test_quality_routes.py
python -m pytest -q -rsf tests/test_parallel_stage_routes.py tests/test_kv_cache_gpt.py tests/test_continuous_batch.py tests/test_engine.py tests/test_reasoning_loop.py tests/test_reasoning_protocol.py tests/test_reasoning_corpus.py tests/test_checkpoint_manager.py tests/test_rollout_budget_contract.py tests/test_training_cycle.py
```

| 历史风险 | 实际覆盖 |
|---|---|
| CUDA 异步 | 单卡预取和实机前后向，未做多流压力测试 |
| 数值 | 掩码、纯硬目标非有限教师、三种 KD 和混合教师梯度对照 |
| 训练状态 | 蒸馏更新与恢复，未跑正式全阶段长训 |
| 生成边界 | 评分首尾位置、裁剪、EOS、错误反馈和预算 |
| KV | 共享前缀、分块与连续批处理，未覆盖所有外部内核 |
| 检查点 | 恢复一致性、配置不匹配拒绝及状态检查 |
| 数据与分词器 | 分区隔离、金标、协议、相同题号和错误终止 |
| 分布式 | 两进程 Gloo 阶段回归，未跑多卡 NCCL |
| 性能 | 单卡长短输入分开计时，未跑编译模式和生产并发 |

P1 风险为截断答案误计正确、旧能力退步被总分掩盖。P2 风险为短输入复用缓存变慢、低精度次序变化。默认保留原评分执行路径。

## 最终增量及验收状态

首轮为 PASS WITH LIMITATIONS。最后一轮云端验收为 BLOCKED。补丁包上传后 SSH 连接中断，重新连接被拒，未确认远端解包、最终文件哈希和测试结果。418 项仅覆盖前一快照。未在 Windows 运行项目或测试。

最后一轮撤回交换取件码增强，并为固定评测增加可选的分领域回退限制。未配置时沿用原有判定。阈值按准确率的绝对差填写，0.02 表示允许下降 2 个百分点。

- `eval.fixed_eval --compare-with ... --max-domain-drop 0.02` 检查同协议同题的各领域得分。正式阶段清单使用 `dev_gate.max_domain_drop`。
- `scripts.training_cycle` 的 `evaluations[i].max_domain_drop` 对常规聊天阶段按评测集分别记录已接受模型在各领域的最高正确数。领域集合或题数变化时拒绝比较。自定义阶段晋级规则继续使用各自的指标。

本地静态检查 `git -c core.whitespace=cr-at-eol diff --check` 通过。仓库原文件含混合换行，保留原有行尾。恢复云端后需复核文件摘要，重跑以下测试并用同一份开发集对原检查点和普通微调检查点启用分领域比较，核实输出和退出码。

```bash
python -m pytest -q -rsf tests/test_quality_routes.py tests/test_fixed_eval.py tests/test_cycle_gates.py tests/test_training_cycle.py data/tests/test_capability_tasks.py tests/test_stage_training.py
```

后续在新 A100 上已复核源码摘要并重跑上述测试，另用同源的两份文本蒸馏检查点验证分领域比较。两者中文开发集均为 0/15，不能由此认定没有遗忘。原 A800 的历史权重未在新实例恢复，原始基线与普通微调的同题对比仍未完成。详见 [A100 验证记录](ampere_quality.md)。
