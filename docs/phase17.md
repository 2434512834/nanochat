# Phase 17 文字评测与推理

**PARTIAL。** 本轮能复现“正常结束但答错”。七组各 34 例开发探针，没有一组答对样本。保留原训练路径、原有评测主入口和默认推理后端。不根据这批样本选模型或启用加速。

- [140 项功能审计和调用点](phase17-audit.md)
- [七组开发集对照](../reports/evaluation/stage_comparison.md) 与 [配对统计](../reports/evaluation/stage_comparison.json)
- [逐条结果](../reports/evaluation/per_sample.jsonl)、[失败清单](../reports/evaluation/failed_samples.jsonl)、[长上下文](../reports/evaluation/BF16/contexts.json)
- [CUDA 正确性](../reports/inference/cuda/inference_correctness.json)、[CPU 正确性](../reports/inference/cpu/inference_correctness.json)、[标准规模计时](../reports/inference/standard/inference_benchmark.md)、[显存](../reports/inference/standard/memory_profile.json)

## 实际模型范围

初始模型是本地随机初始化 GPT 第 0 步，无 BASE 训练证据。SFT（response_ce）和 DPO 各从该源训练 4 步。RLVR 从另一份 warm 第 100 步训练 4 步。BF16 为 response_ce 第 256 步的计算策略，W8 和 W4 的源权重 SHA256 同为 aa468b983c2627551a33be9dc26f3aba7a655eaa416ccfab94d742eebcb17a26。不能把这些独立实验解释为同一条逐级晋级链。共同条件为单层、维度 32、词表 267、上下文上限 4096、SDPA、固定 prompt、温度 0、seed 42、回复上限 16。配置与身份见各模型目录下 run_manifest.json。

|版本|任务通过|EOS|长度截断|平均内容 Token|目标 Loss|BPB|
|---|---|---|---|---|---|---|
|initial|0/34|0%|100%|16|5.5870|8.0603|
|SFT|0/34|0%|100%|16|5.5869|8.0602|
|DPO|0/34|0%|100%|16|5.5869|8.0602|
|RLVR|0/34|100%|0%|1|6.3671|9.1857|
|BF16|0/34|100%|0%|2|4.5377|6.5465|
|W8|0/34|100%|0%|2|4.5379|6.5468|
|W4|0/34|100%|0%|2|4.5405|6.5505|

EOS 只统计 assistant_end。即使产生无效 UTF-8 或乱码也能命中该标记。单独记录 exact、format_ok、empty、truncated、repeat_token、重复三元组、重复句、末尾循环及失败类别。correct 需要答案精确匹配且正常结束。风格任务有四种参考，分别记录主谓宾、实体、数字、否定词命中和压缩比例；未匹配的非空输出保留人工审核，不以短为优，不估算真实幻觉率。过程正确性沿用 eval/reasoning_eval.py 的独立验证器，未在本次固定短答任务上伪造过程标签。

语言指标只对参考回答内容 teacher forcing。prompt 不计入分母。counts 排除 ignore_index、padding 和未监督位置，按总 NLL / 总有效 token 得到 Loss，与 nats/token 相同。PPL 为 exp(Loss)，bits/token 为 Loss/ln2，BPB 仅对正字节目标累加 NLL 后除以字节数和 ln2。Top1/5 按有效位置计算，同分按词表顺序。不同词表优先比较同文本 BPB。此处不能代替完整验证语料。

数据 eval/zh_probe_v1.jsonl 共 102 条，三份独立标识、每份 34 条，五级难度，train 仅保留对照且不接入训练。当前运行只评 dev。原始、规范化、问答对 SHA256 记录于 overlap.json。核查指定三个训练 JSONL，规范化问题未发现完整命中，最大四字符覆盖率 12.5%。同类模板在不同划分间有意复用，未证明模板独立或历史预训练全量隔离。“未见”只描述构造意图。正式留出仍需既有 strict、训练清单和会话/模板审计。

各模型再跑既有 safety development 70 例，合计 490 次，见各 safety.json。context_probes 在 BF16 上使用三位置、key/join、512/1024/2048 三档，共 18 例，规则命中 0。报告记录实际输入长度，未裁切。4096 至 131072 六档无法兼容当前上下文与 16 个生成位置。标准外部数据集未提供，benchmarks.json 给出 unavailable。

21 组配对比较按 group_id 对 31 组重采样 5000 次。四档风格属于一个组。全零比较虽出现 [0,0]，仍为 inconclusive。未认定提升、遗忘或等价，未选最佳。select 只接受 dev，候选须显著优于其他模型。该诊断不写入生产生命周期。

## 实现和调用

- eval/text_suite.py 读取 YAML 并加载原生或量化模型。eval/text_probes.py 提供分母、生成评分、污染检查和配对诊断。eval/text_choices.py 提供任务清点和两个本地选择题适配器。eval/text_context.py 复用长文本生成器。原 eval.__main__ 接口不变。
- nanochat/engine.py 保留已有采样内核并新增可选 min-p 和概率回调。nanochat/request_sampling.py 负责独立 RNG、惩罚和停止条件。nanochat/continuous_batch.py 负责等位置分组、分块、超时、调度预算、有限重试和池。scripts/chat_serve.py 将每请求配置传给调度器；eval/online_bench.py 支持 native 和 openai。scripts/text_inference.py 提供离线候选、正确性与计时。tests/test_text_suite.py 为新增测试。
- configs/eval/{zh_small,stage_compare}.yaml 和 configs/inference/{cpu,cuda,standard}.yaml 是实测配置，prompts.jsonl 为本地批量输入。docs/审计 下两份生命周期文档已追加状态。
- 每个请求携带温度、种子、top_k、top_p、min_p、repetition_penalty、frequency_penalty、presence_penalty、min_new_tokens、stop_sequences、logprobs、top_logprobs 和可选 timeout。生成历史频率与存在惩罚 → 提示及生成历史重复惩罚 → 最小长度掩码 → 贪心或 Top-K、温度 softmax、Min-P、Top-P、独立采样。logprob 为实际最终分布。停止串按编码 ID 后缀匹配，已发送的停止 ID 保留。默认不启用附加约束。离线多候选种子依次加一。连续请求每轮检查超时，不能抢占执行中的 GPU 内核。
- 每次 tick 先处理取消和过期，按同一阶段与位置批处理，可限制 token_budget 并轮转。池按行数与容量分桶，复用前清空逻辑长度和状态，绝不在有效长度外读旧 KV。cache_budget 只限制主要 KV 与长度张量，不承诺覆盖 CUDA 工作区、混合层额外状态或模型。异常的未提交合批最多按行拆分重试一次。不可恢复设备错误终止 Worker。池默认 0，建议保持关闭。

## 复现

在具备现有依赖的 WSL 项目根目录执行。证据包的 fixtures 目录放到仓库根下，若已有同名目录请使用独立工作副本。代码差异基于任务开始前已有未提交修改的工作区。使用新的输出目录，批量输出拒绝覆盖。评测目录支持相同身份恢复，不同 Git SHA、代码、模型、数据或配置应另选目录。

```bash
export NANOCHAT_OFFLINE=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m eval.text_suite --config configs/eval/zh_small.yaml --output reports/evaluation_cpu
python -m eval.text_suite --config configs/eval/stage_compare.yaml --output reports/evaluation
python -m scripts.text_inference batch --config configs/inference/cpu.yaml --input configs/inference/prompts.jsonl --output reports/batch.jsonl
for dev in cpu cuda; do
  for a in validate bench; do
    python -m scripts.text_inference "$a" --config "configs/inference/$dev.yaml" --output "reports/inference/$dev"
  done
done
python -m scripts.text_inference bench --config configs/inference/standard.yaml --scale standard --output reports/inference/standard
python -m pytest -q tests/test_{continuous_batch,generation_config,engine,infer_bench,eval_protocol,zh_eval,paired_compare,kv_cache_gpt,loss_eval,mtp_decode,strict_evaluation,capability_evaluation,inference_weights}.py tests/test_{safety_alignment,runtime_consistency,bf16_gqa_inference,gqa_fp64_reference,benchmark_extensions,mtp_block_attention,stage_preflight_sampling,text_suite,nucleus_sampling,context_policy,context_eval,context_curriculum,near_overlap,bounded_near_overlap,stage_training,stage_exact_restore,precision_compare,strict_run,strict_evidence,chat_protocol,zh_retrieval,quantization_native,checkpoint_manager,training_generation,inference_qkv}.py -rs --tb=short
```

评测原子写入每个样本并校验 checksum，不以文件存在视为成功。CPU 重放后 per_sample.jsonl 哈希一致。额外 Python 审计钩子拒绝 IP connect/sendto，CPU 恢复和本地批量均记录 0 次；协议单测使用进程内字节流，原服务回归另使用回环 HTTP。没有改系统网络设置。正式网络服务吞吐 NOT_VERIFIED。

## 缓存和前向对照

|设备|分块长度|最大绝对误差|最大相对误差|逐位置贪心一致率|训练/推理前向最大差|
|---|---|---|---|---|---|
|CPU FP32|1、7、32|2.3842e−6|0.001068|100%|0|
|4060 Ti 严格 FP32|1、7、32|1.9074e−6|0.001090|100%|0|

以同一 32-token 中文输入作完整前向，比较缓存逐位置 logits，相对误差分母为 max(abs(ref), 1e−12)。原始 TF32 允许模式首轮最大绝对差 0.001676，未通过 torch.testing.assert_close，失败日志 tf32-original.log。明确使用现有 strict_fp32 复测，原始容差保持不变，未把 TF32 标记通过。前缀命中一次，开关、两次复用、两行合批均与独立生成一致。训练前向是同权重模式切换，未更新参数。CPT 4 与 2+2 步回归由 test_stage_exact_restore.py 覆盖。

## 吞吐和显存

RTX 4060 Ti，严格 FP32，固定长度、屏蔽早停、贪心、逐 tick 同步，池关闭与 8 MiB 池的所有序列摘要相同。下表为 standard，一次预热、两次计时，分配及复制包含预热。单位为输出 token/s 和字节。复制仅统计主 K/V，不含其他状态。峰值为进程 CUDA allocated，非纯 KV。

|输入/输出/批量/并发|关→开 吞吐|关→开 分配|关→开 峰值|两侧相同复制量|
|---|---|---|---|---|
|32/32/1/1|709.46 → 682.32|3 → 1|39023104 → 39023104|0|
|128/128/2/4|923.86 → 1044.58|780 → 5|39722496 → 39788032|75297792|
|512/256/4/8|1311.83 → 1259.84|1560 → 9|44987904 → 45250048|1005840384|
|1024/512/8/16|1426.18 → 1448.36|3120 → 17|63676416 → 65249280|8049905664|
|2048/32/16/32|1682.44 → 1509.20|288 → 213|132264960 → 132396032|1622777856|

原先的幂次分桶在最后一行峰值增加 6.24%，限制补齐跨度至 64 并复用已有更大临时张量后增幅约 0.10%。该组吞吐仍下降 10.30%，触发示例门禁。保留默认 pool_bytes=0。门禁上限为吞吐下降 5%、峰值增长 5%、CV 10%。不允许据此自动晋级。smoke 为预热 2、计时 5。所有实测池开关组合在同一形状计时轮末的 allocated 均未增长，未证明长时间无泄漏。服务端等待、模型与调度合计耗时、tokenizer 输入构造、TTFT、TPOT、ITL、P50/P95/P99 见 JSON。没有分离纯内核和 Python 调度开销。网络、序列化、客户端端到端、正式 20 次预热与 10 个独立进程、full 笛卡尔积和长期稳定性均 NOT_VERIFIED。

## 回滚及剩余范围

运行时关闭服务新增参数，不传采样扩展，保持原通用评测入口。精确回滚时先核对交付包 changes.patch 的改动，按相反方向仅撤销本轮差异，保留后续用户修改。新增报告、配置与测试可另存移出；不使用仓库级重置，训练产物不受影响。

本次仅运行关联回归。生产发布、完整历史语料隔离、长稳态、开放域人工裁决、全局页面调度、独立 prefill/decode 双预算和真实异长 ragged 内核未完成。止词串依据独立编码后缀匹配，尚未实现跨不同 BPE 分词的全文匹配。标准数据未自动下载。详见逐项审计。

## 回归记录

最终 WSL 关联回归 759 通过、0 失败、1 跳过，耗时 72.99 秒，含本轮新增 31 项。缺少 flash_attn，原 FA2 用例跳过。初测和途中重复运行未合并计数。证据包保留 latest.xml、错误日志和两种早期分桶方案的性能原始记录。完整回归、生产长稳态和外部标准成绩 NOT_VERIFIED。
