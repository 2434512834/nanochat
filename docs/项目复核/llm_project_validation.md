# 文字 LLM 项目优化实测与回归报告

**PASS WITH LIMITATIONS**　最终 66 个测试文件共 1,038 项，全部通过，0 失败，0 跳过，用时 442.53 秒。中文短文本小模型训练吞吐中位数提升 18.9%，实测峰值显存相同。

[逐项记录与来源](llm_project_evidence.md)涵盖原表 196 行。两轮共 10 条关联到实际改动，合并成五个方向。其余 46 条已有相关实现，59 条用于对照，81 条列明了本轮不引入的理由。约束是保持本地数据身份、有效监督、更新和恢复语义。架构、量化、训练配方及外部数据需要额外质量或资源证据。

## 基线与验收设计

第二轮基线为本地 `main@2771ac156d5a7d8de09b9da28bcf20c1e6e1974d`，检查时与本地跟踪的 `github/main` 相差 0/0。工作区已有 61 处修改、2 处删除及 144 个未跟踪项，含第一轮成果，期间有其他任务并发。只从该提交取本次优化前的加载器、分词器和 CORE 计分实现进行同进程比较，其余依赖沿用同一工作区。没有重置既有工作或修改 Excel。

修改前先检查了[回归规范](../regression-audit-policy.md)、训练入口、缓冲区生命周期、标签与游标、评测调用方和输出消费者。验收顺序为复现缺陷或开销、核对输入和损失、逐步检查更新与恢复、实际入口和分布式边界、交替顺序测量。定向修改前训练与评测相关测试 78 项、分词相关测试 102 项通过。

## 问题、调用链与处理

| 编号及级别 | 问题与根因 | 本地修改及影响范围 | 回归 |
|---|---|---|---|
| 1 · P1 | 固定评测与严格选模提取的训练字段不同，长文包含整题时片段集合相似度可能很低 | [第一轮报告](llm_project_review_and_overlap.md)记录了 fixed_eval、strict 到 training_text 与 near_overlap 的调用关系。统一提取，复用索引，完整包含检测按参数开启 | [重叠](../../tests/test_near_overlap.py)、[选模](../../tests/test_strict_evaluation.py) |
| 2 · P2 | 每批短文本创建线程池，调度开销抵消组批收益 | [RustBPETokenizer.encode](../../nanochat/tokenizer.py) 保留逐项验证和边界符。单线程或至多一条时直接编码，其他批次仅在平均不超过 192 字符、合计不超过 24,576 字符时串行。其余仍走批量接口。线程数是上限 | [分词](../../tests/test_tokenizer.py) |
| 3 · P2 | 每篇文档分配临时张量并反复写掩码 | BASE 训练和验证经 [tokenizing_distributed_data_loader_with_state_bos_bestfit](../../nanochat/dataloader.py) 写入共享 CPU 存储视图。每行真实 token 为连续前缀，故目标为真即前项也为真。整行重写尾部和哨兵，精确填满即停止找更长文档，保留并列顺序、独立文档和重叠掩码 | [尾批和恢复](../../tests/test_dataloader_resume.py) |
| 4 · P1/P2 | CORE 可能静默覆盖重复字段、接受非法答案或缺失提示，且重复编译模板、对无须计分的前缀做全词表归约 | [evaluate_core](../../eval/base_eval.py) 严格解析 JSONL 和基线。[evaluate_example、forward_model](../../eval/core_eval.py) 保留完整上下文和投影，仅从最早计分位置前一位起计算损失。缓存 3 个固定模板，选项均值合并回传，拒绝非有限值。选择题跳过 argmax，平分保留首项，续写要求非空且前缀精确匹配 | [计分和分布式错误](../../tests/test_core_eval_validity.py) |
| 5 · P1 | FP32 下 18 和 24 的 sigmoid 均可舍入到 1，正无穷也会被掩盖。两个 3e38 的负类损失均值可能溢出，标签 2 也曾被接受 | [reward_eval.metrics 与 _rank_documents](../../eval/reward_eval.py) 对二元标签和原始分数做检查，FP64 统计，增加 `roc_auc`。正负同分计半，单类输出 null。按原始分数稳定排序，仍写概率。先写同目录临时文件再用硬链接发布，文件已存在即失败 | [奖励和排序](../../tests/test_online_reward.py) |

上游对照包括 [nanochat 数据组批](https://github.com/karpathy/nanochat/blob/master/nanochat/dataloader.py#L144)、[CORE 计分](https://github.com/karpathy/nanochat/blob/master/nanochat/core_eval.py#L155)、[Transformers 因果损失](https://github.com/huggingface/transformers/blob/main/src/transformers/loss/loss_utils.py)、[BCEmbedding 重排](https://github.com/netease-youdao/BCEmbedding/blob/master/BCEmbedding/models/reranker.py)和 [Open-Instruct 重叠检查](https://github.com/allenai/open-instruct/blob/main/decontamination/README.md)。批量阈值、后缀范围、原始分数排序和发布策略是根据本地运行情况确定的。

## 实测性能

WSL Linux，i5-12490F，单张 RTX 4060 Ti 16 GB，Python 3.12.3，PyTorch 2.9.1+cu128，CUDA 12.8，PyArrow 21，tiktoken 0.11，pytest 8.4.2。OMP 线程数 2。下表分别取各列中位数，时间是整轮墙钟耗时。CPU 百分比为进程时间除以墙钟时间，多线程可超过 100%。峰值为 CUDA 最大已分配显存，不含缓存保留量。

| 工作量 | 旧 → 新 ms | 旧 → 新吞吐 | 吞吐变化 | 峰值 MiB 旧 → 新 | CPU % 旧 → 新 |
|---|---:|---:|---:|---:|---:|
| 中文分词与组批 64 批 | 128.256 → 46.730 | 508,926 → 1,396,811 有效 token/s | +174.5% | 纯 CPU | 153.9 → 106.2 |
| 中文小模型训练 32 步 | 298.201 → 250.850 | 109,597 → 130,285 有效 token/s | +18.9% | 38.577 → 38.577 | 115.2 → 106.2 |
| CORE 选择题 24 次 | 243.841 → 125.994 | 98.43 → 190.49 题/s | +93.5% | 94.521 → 94.521 | 99.3 → 99.3 |
| CORE 上下文选择 24 次 | 205.461 → 110.070 | 116.81 → 218.04 题/s | +86.7% | 76.261 → 76.261 | 104.2 → 102.5 |
| CORE 精确续写 24 次 | 160.657 → 121.755 | 149.39 → 197.12 题/s | +32.0% | 40.521 → 40.521 | 104.2 → 104.2 |

- [仓库中文练习数据](../../data/mid_reviewed/base.jsonl) 共 2,048 条，SHA-256 为 `b233376681bddc0b0e7f2c8a5b9d514c9b9bd49b4c6259d227c5dee7a0bb0229`。取 text 写临时 Parquet，每组 128 行。共享一次训练的 BPE，目标词表 512，实际 419，模型补齐到 448。B=4，T=256，连续打包，候选缓冲和分词批均为 64，分词线程上限 4。
- 初次只改打包，独立加载加快约 12.5%，中文训练从 112,455 降至 108,508 有效 token/s。继续测得 64 条各 128 字符中文短批直接编码约 1.08 ms，并行约 3.19 ms。各 512 字符时约 4.87 与 4.41 ms，因此只在短批减少调度。阈值仍受主机和文本分布影响。
- 最终测试交替先后顺序，丢弃一轮预热，每次再预热一步。加载测 9 对，每轮 65,273 个监督目标。训练测 11 对，每轮 32,682 个目标，11 对新版均更快、目标数和末步损失逐对一致，末步损失约 3.720。固定随机种子 1234，每轮恢复初始权重并新建 AdamW，学习率 0.001。GPT 两层、宽 64、2 个查询头、1 个 KV 头，SDPA、FP32。计时包含取数、传输、前后向和更新，不含保存或评测。
- CORE 使用两层 BF16 GPT、词表 8192、长度上限 256、字节分词替身、约 189 字节提示和短续写。每类重复同一合成题，预热后 7 对，三种判定一致。它测量固定形状的评分开销，不能推断标准题库准确率或总体加速。
- CUDA Event 的训练、选择、上下文选择、续写时间分别为 314.825 → 264.878、237.989 → 124.514、208.050 → 114.293、164.918 → 126.342 ms。WSL 下与主机计时有差异。训练期间 nvidia-smi 整卡采样平均 20.64% → 21.21%，含预热及并发进程。CORE 未测独占利用率。没有单独测量奖励评估速度。

## 数值与历史回归

同一设备和精度内分别比较基线、新版。B=2，T=64，AdamW 关闭 foreach，学习率 0.001，取连续三步。下表为中文数据，梯度范数和参数改变量为第 3 步 L2 范数。逐步损失、梯度、参数、优化器状态分别用精确相等检查，贪心输出也一致。不同精度之间允许数值差异。

| 设备与精度 | 三步损失 | 梯度范数 | 参数改变量 |
|---|---|---:|---:|
| CPU FP32 | 6.036686 → 5.994979 → 5.950898 | 1.044185 | 0.271236 |
| CUDA FP32 | 6.036422 → 5.993206 → 5.952989 | 1.021388 | 0.276412 |
| CUDA FP16 | 6.037223 → 5.996732 → 5.955710 | 1.025350 | 0.271396 |
| CUDA BF16 | 6.036783 → 5.999440 → 5.959092 | 0.991145 | 0.266294 |

| 历史风险 | 本轮检查与边界 |
|---|---|
| CUDA、异步与生命周期 | CPU 视图只写预分配存储，沿用原同步传输。35 个中文 CUDA 批次连同元数据精确一致。预取路径另跑回归，未新增异步流 |
| 数值与溢出 | 上表四种路径的损失、梯度范数和更新均有限且更新非零。CORE 计分位置或均值非有限时拒绝。奖励 250 组随机含并列样本与正负穷举结果一致 |
| 训练阶段与零监督 | BASE 实际小模型训练及恢复、阶段训练、SFT 回答掩码、偏好与强化采样定向验证。空评测分片无有效目标。未全程训练 MID、SFT 或 RLVR |
| 采样与上下文 | 真实 BPE 贪心生成 4 个 token 的对照、上下文边界和生成预算回归。没有改采样分布或上下文上限 |
| KV 缓存与注意力 | 从代表配置中取明确给出的 13 组头数，CUDA SDPA、FP32、1 层、每头宽 16、批量 2。完整 12 位与 7+4+1 缓存分块输出的最大绝对差 5.96e-7，argmax 一致，前后向有限 |
| 检查点与数据身份 | [BASE 四步回归](../../tests/test_base_four_step_resume.py)对比连续四步和第 2 步中断再恢复，覆盖实际输入、目标、位置、模型状态、优化器、学习率和随机数状态。此项为 CPU 小模型、关闭编译 |
| 数据与分词 | 2,048 条整批及分批 token ID 相同。另有 552 个合成批次逐项相同，覆盖训练与验证、T=1/5/32/128、不同公平策略、连续或独立文档、无重叠或至多 4 位重叠、读游标重放。独立文档也验证了四种设备精度的三步更新 |
| 分布式与优化器 | 两进程 Gloo，两个分片分别 9 和 0 个监督目标，空分片文档 ID 全为 -1。5 道合成题得分 0.6。进程 1 出现非法 gold 时双方均收到错误。竞争写同一排序文件只发布一份完整的 20 行结果。未测多卡 NCCL |
| 性能与质量 | 见性能表。首版出现过端到端退化，调整分词后重新实测。AUC 只衡量模型对正负样本的排序，无法证明通用文本质量提升 |

头数组合为 32/2、32/8、32/32、16/4、16/2、40/8、15/5、28/4、40/40、48/8、24/2、64/1、24/4。探针使用本地 GPT、随机权重和词表 128，只覆盖头数与缓存分组，未复制外部模型的投影、路由、位置编码或多模态结构。

## 测试入口与复核

在 WSL 项目根目录使用已有 Linux 虚拟环境。初次扩展测试缺少 ijson 和 jsonschema，离线安装到隔离临时目录，未改依赖文件。一次 BASE 归档碰上源码正在修改，保护检查中止。源码稳定后重跑，未放宽检查。独立实验中纠正了 Gloo 启动环境和连续打包返回值的解包方式，均已重新执行。

```bash
source ~/.venvs/nanochat-fa2-cu128/bin/activate
export OMP_NUM_THREADS=2
set -e
depdir=$(mktemp -d)
uv pip install --offline --target "$depdir" ijson==3.6.0 'jsonschema>=4.18'
export PYTHONPATH="$depdir"
python -m pytest --tb=short -q -ra \
  tests/test_dataloader_resume.py tests/test_document_boundaries.py \
  tests/test_distributed_dataloader_config.py tests/test_cpu_prefetch.py \
  tests/test_prefetch_budget.py tests/test_base_four_step_resume.py \
  tests/test_base_signal_resume.py tests/test_exposure_audit.py \
  tests/test_loss_eval.py tests/test_core_eval_validity.py \
  tests/test_raw_logits_precision.py tests/test_context_policy.py \
  tests/test_eval_buckets.py tests/test_online_reward.py \
  tests/test_training_plan.py tests/test_ar_candidates.py \
  tests/test_reward_system.py tests/test_text_profiles.py \
  tests/test_model_config.py tests/test_model_type.py \
  tests/test_model_optimization_config.py tests/test_attention_upgrades.py \
  tests/test_kv_cache_gpt.py tests/test_moe_grouped.py \
  tests/test_training_routes.py tests/test_quality_routes.py \
  tests/test_training_extensions.py tests/test_stage_training.py \
  tests/test_stage_input_integrity.py tests/test_review_dpo_pair.py \
  tests/test_sft_answer_span.py tests/test_regional_sft.py \
  tests/test_chat_rl_rollout.py tests/test_rollout_budget_contract.py \
  tests/test_training_generation.py tests/test_near_overlap.py \
  tests/test_fixed_eval.py tests/test_eval_protocol.py \
  tests/test_strict_evaluation.py tests/test_strict_run.py \
  tests/test_text_integrity.py tests/test_mix_calibration.py \
  tests/test_optimizer_gradient_policy.py tests/test_training_stability.py \
  tests/test_embedding_precision_optimizer.py tests/test_checkpoint_faults.py \
  tests/test_engine.py tests/test_generation_config.py \
  tests/test_cpt_routes.py tests/test_training_cycle.py \
  tests/test_continual.py tests/test_context_eval.py \
  tests/test_scaling_holdout.py tests/test_gdn_qsa.py \
  tests/test_qwen4_teacher.py tests/test_lr_policy.py \
  tests/test_gate_ablation.py tests/test_tokenizer.py \
  tests/test_bench_tokenizer_zh.py tests/test_chat_protocol.py \
  tests/test_training_stats.py tests/test_stage_prefetch.py \
  tests/test_provenance_cache.py tests/test_attention_dropout.py \
  tests/test_checkpoint_manager.py data/tests/test_quality_provenance.py
```

另用临时目录保存单层 GPT、上下文 128、词表 265 的检查点和三类各 3 道合成题，执行 `python -m eval.base_eval --eval core --model-tag core --step 1 --device-type cuda --attention-backend sdpa`，确认重新装载并写出 CSV。奖励回归通过 [test_quality_ranking_and_independent_eval](../../tests/test_online_reward.py) 调用训练与评估入口，覆盖训练重叠拒绝、独立评估和排序输出。

<details>
<summary>复核 13 组查询头和 KV 头的本地探针</summary>

在上述 WSL 环境和仓库根目录运行。最大差值来自本机实测，脚本复核有限性、最大绝对误差和逐位置预测。

```bash
python - <<'PY'
import torch
from nanochat.gpt import GPT, GPTConfig
from nanochat.engine import KVCache

torch.manual_seed(44)
pairs = [(32, 2), (32, 8), (32, 32), (16, 4), (16, 2), (40, 8), (15, 5),
         (28, 4), (40, 40), (48, 8), (24, 2), (64, 1), (24, 4)]
for heads, kv in pairs:
    cfg = GPTConfig(sequence_len=12, vocab_size=128, n_layer=1, n_head=heads,
                    n_kv_head=kv, n_embd=heads*16, compute_dtype="float32", window_pattern="L")
    model = GPT(cfg)
    model.init_weights()
    model.to("cuda")
    model.configure_attention_backend(torch.device("cuda"), "sdpa")
    x = torch.randint(0, 128, (2, 12), device="cuda")
    with torch.no_grad():
        model.lm_head.weight.normal_(std=0.02)
    loss = model(x, x.roll(-1, 1))
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    assert torch.isfinite(loss) and norm > 0
    model.eval()
    with torch.no_grad():
        full = model(x)
        cache = KVCache(2, kv, 12, 16, 1, "cuda", torch.float32)
        partial = torch.cat([model(z, kv_cache=cache) for z in x.split([7, 4, 1], dim=1)], dim=1)
        torch.testing.assert_close(partial, full, atol=1e-5, rtol=1e-5)
        assert torch.equal(partial.argmax(-1), full.argmax(-1))
        print(heads, kv, loss.item(), norm.item(), (partial-full).abs().max().item())
PY
```

</details>

## 结论与限制

**PASS WITH LIMITATIONS**。最终联合回归 1,038/1,038 通过，早期和专项运行不重复计入。数据通路、训练更新和恢复在所测范围内保持一致。旧数据若含重复键、非法答案或非有限数，现在会直接报错。下游若严格限制 JSON 字段，需识别新增的 `roc_auc` 及其单类空值。质量排序输出目录需要支持同文件系统硬链接。

本次没有逐个安装、训练外部项目，也没有对全量语料、多节点、其他 GPU、完整编译训练或长周期收敛做验收。可确认的是本地短文本负载的吞吐改善和评测错误的拦截。模型能力、生产吞吐和大规模资源收益均未验证。
