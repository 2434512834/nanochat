# 九项候选的仓内核验

## 修改前记录

基线为 main ce3656f 加已有工作区，云端隔离副本 /root/nanochat-candidates.6g2mQE/baseline。范围是所列九项在本项目的增量价值，未对 183 行来源重新评级。遵照 AGENTS.md 和 docs/regression-audit-policy.md，沿用已获授权的云端 Linux。

- P1。SFT 的 evaluation_batches 在 track_regions 下产生六元组。验证传入 region_weights，但 run_final_test 未传，evaluate_sft_metrics 会拒绝六元组。先用 token_weighted + 独立测试集复现，再比较修复前后，检查报告、权重和恢复。仅在显式请求时额外统计正文，不能扩大默认 argmax 或混淆正文、答案区间、EOS 与自由生成。
- P2。BASE 的 LayerMonitor.finish 调用 observe，已有滚动告警。缺口在 GAP 事件不能直接追溯历史基准和异常样本。复用原条件，只给告警增加有限元数据，不泄露正文，不改变 history、LR 或训练图。用注入突增和四步续训检查。
- P1。检查 projected_loss、linear_ce、softcap_ce 的空分片及混合累积，对照有效样本梯度和参数。检查 QSA._mask、_compact_indices 对不等长文档、并列分数、尾组和未来位置的选择，比较独立可见集合。通过则保持算法。
- 复核现有打包及其他候选。未证明净收益的策略不改默认。主要风险有分布式计数偏差、额外显存、续训漂移和日志暴露。禁止启动 D32 正式训练。

## 结果与处置

| 行 | 本项目核验 | 决定 |
|---|---|---|
| 46 | nanochat/layer_monitor.py、scripts/base_train.py。原有告警只标示 loss/spike。用低历史基线 0.1 注入一次告警，真实第 1 步损失约 5.58557，事件倍率 55.86，学习率与 update 一致，覆盖两个 microbatch。 | 保留 GAP 告警上下文。仅 --gap-every 采样步，需 --track-packed-refs 才能提供样本引用。记录当步至多 8 条引用和总数，不保存样本文本。无正基线时倍率为空。 |
| 82 | tests/test_optimization_candidates.py 对普通、分块、融合 softcap 和实验 linear CE 分别在累积首尾插入空分片。与仅有效监督的同路径梯度、SGD 权重严格相等。原有全空保护、两进程 Gloo 和 CUDA 参考对照继续通过。 | 加测试，保持原有有效监督归一化。 |
| 193 | 新测试逐行枚举两个不同文档布局的同分 QSA，预算 8，块宽 4。密集和分块索引均与独立因果集合相同，覆盖未满、超预算和文档尾部。复跑 KV、多段预填和索引梯度模式。 | 加测试，未改 QSA/DSA 算法。 |
| 16 | experiments/packing_preflight.py 实际调用 LCCC、render_complete_supervised_prefix 和 ConversationPacker。固定文档，改变缓冲区，检查每条样本的监督数、去重、丢弃与裁切。 | 保留离线预检，不自动切换缓冲区。 |
| 144 | eval/loss_eval.py、scripts/chat_sft.py、scripts/training_cli.py。训练入口原先只对 EOS 算准确率。区域加权的最后测试因漏传 region_weights 直接抛出 ValueError。 | 修复六元组传参并新增 --sft-content-accuracy。评测才额外计算 argmax，默认保留 EOS 行计算。 |
| 131 | 对微型模型用 lm_head 钩子检查 softcap 前输出。第 2 步最大绝对值 0.04531，最大 logsumexp 为 5.59487，未发现非有限值。 | 仅离线筛查，未增加常驻监控或正则项。 |
| 15 | 同一模型第 1、2 步参数在内存中等权平均。LCCC 验证样本上的 CE 从 5.579108 变为 5.579008，但正文命中从 16/3240 变为 3/3240，EOS 均为 1/172。 | 信号不一致，忽略。两步小模型最多用于筛查。 |
| 21 | scripts/stage_train.py、nanochat/training_routes/distillation.py 已提供 --kd-loss=topk 和 --teacher-top-k。复跑蒸馏梯度、空标签、CPT 续训。 | 保持已有开关，未证明优于完整教师分布。 |
| 66 | experiments/rl_overlong.py 已提供影子评分。两组各 4 条小型 RL 轨迹，惩罚 0.2 后均分从 0.5 降到 0.3，有动作且奖励有差异的组数仍各为 1。 | 未增加有效信号。仅重算历史分数，未改变训练奖励或证明策略改善。 |

## 正确性及代价

- 复现命令为 `python -m pytest -q tests/test_sft_trajectory.py -k token_weighted`。修复前在 run_final_test 报 SFT evaluation batches require targets and document IDs。修复后用不同长度的验证和测试样本，两个报告都有 weighted_loss。单条测试 EOS 命中 1/1，正文 14/35，首个正文词元 0/1。验证样本分别为 1/1、13/26、1/1。开关前后共有评测字段、训练更新记录、模型与优化器张量逐项相等。
- 正文定义为有监督且字节长度大于零的非 EOS 词元。每行开头、非正文间隔或新文档后重新计首词元。该指标使用正确前缀，含受监督的推理文本，不能代替答案区间 CE、整句精确匹配或自由生成终止率。分布式按全局分子分母汇总。
- A800 上用小型单层 FP32 夹具的第 2 步权重和字节词表，LCCC val 前 512 条在上下文 64 下保留 171 条。两次预热后交替测 6 轮，评测中位耗时 42.52 → 46.08 ms，峰值已分配显存 37,211,136 → 37,212,672 字节。CPU 中位耗时 43.65 → 51.89 ms。诊断有额外成本，没有证据表明整步训练加速或模型变强。未把此小模型当作正式中文基线。
- LCCC train 前 2048 条，Regex 13K，批大小 4。表中列出总输入位置及其中的填充位置。每一长度内保留文档、逐样本监督数、总裁切数和拒绝原因一致。总位置含最后一批，打包计时不代表训练吞吐。

| 长度 | 缓冲区 1 | 缓冲区 8 | 缓冲区 32 | 默认 100 | 文档保留 | 监督数 | 裁切 |
|---|---|---|---|---|---|---|---|
| 128 | 91136 / 17426 | 75264 / 1665 | 74752 / 1229 | 74752 / 1271 | 2046 | 31216 | 1259 |
| 512 | 79872 / 4396 | 75776 / 337 | 75776 / 356 | 75776 / 369 | 2048 | 32012 | 0 |

```bash
python -m experiments.packing_preflight /hy-tmp/datasets/LCCC-Base/parquet/lccc_base /hy-tmp/lccc-bpe/tokenizer --sha256 23ce12c79ba79270665513d6f9511faee88a4f5db9ef38522d8d08acc2d8a389
```

## 九类历史风险

1. CUDA 生命周期经过真机前反向和同步计时，未做多流压力测试。
2. 数值检查覆盖空分片、融合参考、非有限评测损失和零基线。
3. 训练正确性覆盖真实 BASE、加权 SFT、CPT 和小型 RL 入口，不外推至所有阶段。
4. 生成覆盖缓存采样与 EOS 边界，不以正文指标推断生成能力。
5. KV 与注意力覆盖同分、尾块、分段预填和索引梯度，未跑长上下文压力。
6. 恢复覆盖 BASE 四步与 2+2、SFT 进程中断和恢复。未改检查点协议。
7. 数据和分词器覆盖真实语料、监督掩码和覆盖率校验，未变更词表。
8. 分布式覆盖两进程 CPU Gloo 的空 rank、梯度、评测归约。仅一张 A800，未验证多卡 NCCL。
9. 性能仅测评测开销和输入位置占用。未改训练配方，未证明端到端提速。

## 验证和交付

- Ubuntu 22.04，Python 3.11.10，A800 80 GB PCIe 单卡。按运行批次列结果，存在重复用例，不能相加当成独立覆盖数。CPU 主要套件 86 通过、15 跳过。A800 两批分别 76 和 55 通过。补充 CPU 80 通过、15 跳过，RL 两项通过。跳过项包含 CUDA、BF16 条件，GPU 组单独跑了融合损失、QSA、蒸馏、评测和采样。
- 工作区有其他并行修改。另取包含当时并行改动的快照，在独立目录运行 `python -m pytest -q --tb=short -rs tests/test_sft_trajectory.py::test_token_weighted_final_test_scores_region_batches tests/test_optimization_candidates.py tests/test_base_four_step_resume.py -k "not failed_resume"`，13 通过、6 CUDA 跳过、1 项未选。失败恢复用例已在首轮 CPU 运行。之后另有 FSDP 代码变动，不属于本次验证快照。
- 本地原始包 `outputs/candidates-6g2mQE-results.tgz` 含 before.log、plain.json、scored.json、sample-event.json、packing.json、ab-*.json、shadow.json、replay.py、reproduce.sh、分组日志、source.sha256 和 SHA256SUMS。解包后在该目录执行 `sha256sum -c SHA256SUMS`。复现实验使用新副本和空输出目录，环境和路径见脚本。包含首轮失败轨迹和并行改动复测的日志。原始包 SHA256 为 `3aeba8992698ca1c5f537394a46e7afcfc4988742fca19bcbee662dc930d0b50`。工作区复测增量包 `outputs/candidates-6g2mQE-merged.tgz` 的 SHA256 为 `e11e653ae572500cf96bd2b9c30a77041f681fdf7bc4a433466a8f8a5cf45e57`。
- 本专项 **PASS WITH LIMITATIONS**。未重跑全仓库，未做完整多卡、长上下文和多种子能力验收。D32 正式训练 **BLOCKED**，未启动。未推送、未覆盖历史权重和语料。
