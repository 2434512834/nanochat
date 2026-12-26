# Phase 17 文字评测与推理审计

基线 main，969605f505095606950f5ed4fa35be52d92606be，修改前 WSL git status --short 1135 行，含既有删除、未跟踪文档、引擎、连续批处理及服务改动。原工作区保留。AGENTS.md 指定的规范位于 docs/regression-audit-policy.md。两份生命周期材料实际位于 docs/审计。审计的编号沿用附件开头清单，后半段重编的开发主题按功能映射。行号指本次交付工作副本。表中入口表示调用位置或依赖边界，缺失项不代表实现。

## 事前基线与约束

WSL Linux，Python 3.10.20，PyTorch 2.9.1+cu128，RTX 4060 Ti，离线环境。初测 298 通过、1 跳过。原服务将 /generate 请求经 _Worker 交给 ContinuousBatch.tick；其中固定温度 0，临时 KV 每轮构造，异常分支清空 streams。online_bench 只读 data 事件。已有 eval.capabilities、strict_run、paired_compare、near_overlap、zh_scoring 和 context_probes。阶段模型由 scripts/training_cycle.py:306 run_cycle 调用评测与门禁；此次独立探针不写正式晋级状态。

计划先以既有套件建立基线，新增全局分母、结束与内容拆分、恢复绑定、混合采样和请求隔离测试，再对照同源量化包、CPU/CUDA 和池开关。九类风险的检查点依次为同步计时与取消释放、非有限值和原始容差、CPT 断点、随机种子与超限、KV 状态清理、文件摘要与恢复、训练清单与词表身份、原优化器不变及单卡边界、分配与吞吐分开计量。未调整模型、词表、已有检查点、训练数据或训练目标。

## 逐项证据

|编号|能力|修改前|当前边界|文件及调用点|证据或缺口|
|---|---|---|---|---|---|
|E01|Loss 评测|分散统计|全局分母|eval/text_suite.py:97 evaluate → eval/text_probes.py:72 counts|test_denominators|
|E02|BPB 评测|分散统计|全局分母|eval/text_suite.py:97 evaluate → eval/text_probes.py:72 counts|test_denominators|
|E03|Perplexity 困惑度|分散统计|全局分母|eval/text_suite.py:97 evaluate → eval/text_probes.py:72 counts|test_denominators|
|E04|Token 正确率|分散统计|全局分母|eval/text_suite.py:97 evaluate → eval/text_probes.py:72 counts|test_denominators|
|E05|中文语言能力|专项覆盖不统一|固定参考诊断，开放回答需复核|eval/text_suite.py:97 evaluate → eval/text_probes.py:115 score|per_sample.jsonl|
|E06|英文语言能力|有任务入口|正式数据 NOT_VERIFIED|eval/strict_run.py:129 run → eval/strict_evidence.py:101 collect|benchmarks.json|
|E07|数学计算能力|专项覆盖不统一|固定参考诊断，开放回答需复核|eval/text_suite.py:97 evaluate → eval/text_probes.py:115 score|per_sample.jsonl|
|E08|逻辑推理能力|专项覆盖不统一|固定参考诊断，开放回答需复核|eval/text_suite.py:97 evaluate → eval/text_probes.py:115 score|per_sample.jsonl|
|E09|代码生成能力|有任务入口|正式数据 NOT_VERIFIED|eval/strict_run.py:129 run → eval/strict_evidence.py:101 collect|benchmarks.json|
|E10|常识知识能力|专项覆盖不统一|固定参考诊断，开放回答需复核|eval/text_suite.py:97 evaluate → eval/text_probes.py:115 score|per_sample.jsonl|
|E11|阅读理解|专项覆盖不统一|固定参考诊断，开放回答需复核|eval/text_suite.py:97 evaluate → eval/text_probes.py:115 score|per_sample.jsonl|
|E12|指令遵循|专项覆盖不统一|固定参考诊断，开放回答需复核|eval/text_suite.py:97 evaluate → eval/text_probes.py:115 score|per_sample.jsonl|
|E13|多轮对话|专项覆盖不统一|固定参考诊断，开放回答需复核|eval/text_suite.py:97 evaluate → eval/text_probes.py:115 score|per_sample.jsonl|
|E14|长上下文能力|已有探针|分位置实测|eval/text_context.py:8 context_rows → eval/context_probes.py:89 build_probe|contexts.json|
|E15|上下文信息检索|已有探针|分位置实测|eval/text_context.py:8 context_rows → eval/context_probes.py:89 build_probe|contexts.json|
|E16|中文自然度|有人工复核|未收集人工裁决|eval/faithfulness_review.py:27 prepare → summarize|NOT_VERIFIED|
|E17|事实准确性|专项覆盖不统一|固定参考诊断，开放回答需复核|eval/text_suite.py:97 evaluate → eval/text_probes.py:115 score|per_sample.jsonl|
|E18|幻觉率|有人工复核|未收集人工裁决|eval/faithfulness_review.py:27 prepare → summarize|NOT_VERIFIED|
|E19|安全对齐能力|有安全评测|合成答案判定|eval/text_suite.py:231 run → eval/safety.py:71 metrics|safety.json|
|E20|拒答与过度拒答|有安全评测|合成答案判定|eval/text_suite.py:231 run → eval/safety.py:71 metrics|safety.json|
|E21|MMLU|已有部分任务|本地数据 unavailable|eval/text_choices.py:45 local；eval/strict_run.py:129 run|benchmarks.json|
|E22|GSM8K|已有部分任务|本地数据 unavailable|eval/text_choices.py:45 local；eval/strict_run.py:129 run|benchmarks.json|
|E23|ARC|已有部分任务|本地数据 unavailable|eval/text_choices.py:45 local；eval/strict_run.py:129 run|benchmarks.json|
|E24|HumanEval|已有部分任务|本地数据 unavailable|eval/text_choices.py:45 local；eval/strict_run.py:129 run|benchmarks.json|
|E25|C-Eval|已有部分任务|本地数据 unavailable|eval/text_choices.py:45 local；eval/strict_run.py:129 run|benchmarks.json|
|E26|CMMLU|已有部分任务|本地数据 unavailable|eval/text_choices.py:45 local；eval/strict_run.py:129 run|benchmarks.json|
|E27|IFEval|已有部分任务|本地数据 unavailable|eval/text_choices.py:45 local；eval/strict_run.py:129 run|benchmarks.json|
|E28|LongBench|已有部分任务|本地数据 unavailable|eval/text_choices.py:45 local；eval/strict_run.py:129 run|benchmarks.json|
|E29|MATH|已有部分任务|本地数据 unavailable|eval/text_choices.py:45 local；eval/strict_run.py:129 run|benchmarks.json|
|E30|HellaSwag|缺本地统一适配|新增条件似然，正式数据 unavailable|eval/text_choices.py:45 local → choices|test_local_choices|
|E31|TruthfulQA|缺本地统一适配|新增条件似然，正式数据 unavailable|eval/text_choices.py:45 local → choices|test_local_choices|
|E32|BBH|已有部分任务|本地数据 unavailable|eval/text_choices.py:45 local；eval/strict_run.py:129 run|benchmarks.json|
|E33|自定义中文评测集|专项覆盖不统一|固定参考诊断，开放回答需复核|eval/text_suite.py:97 evaluate → eval/text_probes.py:115 score|per_sample.jsonl|
|E34|原文复制|专项覆盖不统一|固定参考诊断，开放回答需复核|eval/text_suite.py:97 evaluate → eval/text_probes.py:115 score|per_sample.jsonl|
|E35|文本反转|专项覆盖不统一|固定参考诊断，开放回答需复核|eval/text_suite.py:97 evaluate → eval/text_probes.py:115 score|per_sample.jsonl|
|E36|信息提取|专项覆盖不统一|固定参考诊断，开放回答需复核|eval/text_suite.py:97 evaluate → eval/text_probes.py:115 score|per_sample.jsonl|
|E37|格式转换|专项覆盖不统一|固定参考诊断，开放回答需复核|eval/text_suite.py:97 evaluate → eval/text_probes.py:115 score|per_sample.jsonl|
|E38|基础计算|专项覆盖不统一|固定参考诊断，开放回答需复核|eval/text_suite.py:97 evaluate → eval/text_probes.py:115 score|per_sample.jsonl|
|E39|实体识别|专项覆盖不统一|固定参考诊断，开放回答需复核|eval/text_suite.py:97 evaluate → eval/text_probes.py:115 score|per_sample.jsonl|
|E40|主语保持|专项覆盖不统一|固定参考诊断，开放回答需复核|eval/text_suite.py:97 evaluate → eval/text_probes.py:115 score|per_sample.jsonl|
|E41|否定理解|专项覆盖不统一|固定参考诊断，开放回答需复核|eval/text_suite.py:97 evaluate → eval/text_probes.py:115 score|per_sample.jsonl|
|E42|数量理解|专项覆盖不统一|固定参考诊断，开放回答需复核|eval/text_suite.py:97 evaluate → eval/text_probes.py:115 score|per_sample.jsonl|
|E43|指代消解|专项覆盖不统一|固定参考诊断，开放回答需复核|eval/text_suite.py:97 evaluate → eval/text_probes.py:115 score|per_sample.jsonl|
|E44|上下文记忆|专项覆盖不统一|固定参考诊断，开放回答需复核|eval/text_suite.py:97 evaluate → eval/text_probes.py:115 score|per_sample.jsonl|
|E45|语义保持|专项覆盖不统一|固定参考诊断，开放回答需复核|eval/text_suite.py:97 evaluate → eval/text_probes.py:115 score|per_sample.jsonl|
|E46|风格控制|专项覆盖不统一|固定参考诊断，开放回答需复核|eval/text_suite.py:97 evaluate → eval/text_probes.py:115 score|per_sample.jsonl|
|E47|未知问题处理|专项覆盖不统一|固定参考诊断，开放回答需复核|eval/text_suite.py:97 evaluate → eval/text_probes.py:115 score|per_sample.jsonl|
|E48|泛化能力|专项覆盖不统一|固定参考诊断，开放回答需复核|eval/text_suite.py:97 evaluate → eval/text_probes.py:115 score|per_sample.jsonl|
|E49|重复生成检测|专项覆盖不统一|固定参考诊断，开放回答需复核|eval/text_suite.py:97 evaluate → eval/text_probes.py:115 score|per_sample.jsonl|
|E50|正常结束能力|专项覆盖不统一|固定参考诊断，开放回答需复核|eval/text_suite.py:97 evaluate → eval/text_probes.py:115 score|per_sample.jsonl|
|E51|固定评测集|已有 strict 和近似检测|已知清单检查，四元覆盖|eval/text_probes.py:17 inventory → eval/near_overlap.py:18 _normalize|overlap.json、test_leakage|
|E52|评测数据污染检测|已有 strict 和近似检测|已知清单检查，四元覆盖|eval/text_probes.py:17 inventory → eval/near_overlap.py:18 _normalize|overlap.json、test_leakage|
|E53|近似重复检测|已有 strict 和近似检测|已知清单检查，四元覆盖|eval/text_probes.py:17 inventory → eval/near_overlap.py:18 _normalize|overlap.json、test_leakage|
|E54|A/B 模型对比|已有配对统计|分组重采样与遗忘样本|eval/text_probes.py:181 compare → eval/paired_compare.py:13 paired_stats|stage_comparison.json|
|E55|Bootstrap 置信区间|已有配对统计|分组重采样与遗忘样本|eval/text_probes.py:181 compare → eval/paired_compare.py:13 paired_stats|stage_comparison.json|
|E56|训练阶段晋级门禁|已有正式门禁|开发集可选，报告不发布|eval/text_suite.py:231 run；eval/strict.py:259 select|regression_gates.json|
|E57|自动选择最佳 Checkpoint|已有正式门禁|开发集可选，报告不发布|eval/text_suite.py:231 run；eval/strict.py:259 select|regression_gates.json|
|E58|跨阶段能力退化检测|已有配对统计|分组重采样与遗忘样本|eval/text_probes.py:181 compare → eval/paired_compare.py:13 paired_stats|stage_comparison.json|
|E59|灾难性遗忘检测|已有配对统计|分组重采样与遗忘样本|eval/text_probes.py:181 compare → eval/paired_compare.py:13 paired_stats|stage_comparison.json|
|E60|统一评测报告|无统一样本恢复|身份绑定与原子写入|eval/text_suite.py:179 evaluate_one → atomic|test_resume、run_manifest.json|
|E61|推理精度损失评测|已有量化对照|同源 BF16/W8/W4|eval/text_suite.py:40 load → nanochat/quantization/artifact.py:100 load|stage_comparison.json|
|E62|量化前后能力对比|已有量化对照|同源 BF16/W8/W4|eval/text_suite.py:40 load → nanochat/quantization/artifact.py:100 load|stage_comparison.json|
|E63|不同模型架构对比|可指定模型|跨架构、跨卡 NOT_VERIFIED|eval/text_suite.py:40 load → nanochat/checkpoint_manager.py:729 build_model|run_manifest.json|
|E64|Tokenizer 对比评测|已有独立入口|本轮同一词表|eval/tok_eval.py:209 print_comparison|NOT_VERIFIED|
|E65|跨硬件评测一致性|可指定模型|跨架构、跨卡 NOT_VERIFIED|eval/text_suite.py:40 load → nanochat/checkpoint_manager.py:729 build_model|run_manifest.json|
|E66|评测断点续跑|无统一样本恢复|身份绑定与原子写入|eval/text_suite.py:179 evaluate_one → atomic|test_resume、run_manifest.json|
|E67|评测结果版本管理|无统一样本恢复|身份绑定与原子写入|eval/text_suite.py:179 evaluate_one → atomic|test_resume、run_manifest.json|
|E68|自动失败样本分类|专项覆盖不统一|固定参考诊断，开放回答需复核|eval/text_suite.py:97 evaluate → eval/text_probes.py:115 score|per_sample.jsonl|
|I01|自回归生成|已有|默认保留|nanochat/engine.py:425 generate_steps → _sample_next_token|test_engine.py|
|I02|Greedy Search|已有|默认保留|nanochat/engine.py:425 generate_steps → _sample_next_token|test_engine.py|
|I03|Temperature|已有|默认保留|nanochat/engine.py:425 generate_steps → _sample_next_token|test_engine.py|
|I04|Top-K|已有|默认保留|nanochat/engine.py:425 generate_steps → _sample_next_token|test_engine.py|
|I05|Top-P|已有|默认保留|nanochat/engine.py:425 generate_steps → _sample_next_token|test_engine.py|
|I06|Min-P|连续路径仅贪心|按请求配置和 RNG|nanochat/request_sampling.py:80 draw → nanochat/engine.py:202 _sample_next_token|test_text_suite.py|
|I07|重复惩罚|连续路径仅贪心|按请求配置和 RNG|nanochat/request_sampling.py:80 draw → nanochat/engine.py:202 _sample_next_token|test_text_suite.py|
|I08|Frequency Penalty|连续路径仅贪心|按请求配置和 RNG|nanochat/request_sampling.py:80 draw → nanochat/engine.py:202 _sample_next_token|test_text_suite.py|
|I09|Presence Penalty|连续路径仅贪心|按请求配置和 RNG|nanochat/request_sampling.py:80 draw → nanochat/engine.py:202 _sample_next_token|test_text_suite.py|
|I10|Stop Sequences|连续路径仅贪心|按请求配置和 RNG|nanochat/request_sampling.py:80 draw → nanochat/engine.py:202 _sample_next_token|test_text_suite.py|
|I11|多轮对话推理|已有会话模板|固定与自历史分开|scripts/safety_eval.py:15 respond → nanochat/agent/inference.py:32 ModelResponder|safety.json|
|I12|流式输出|已有原生服务|保留 NDJSON|scripts/chat_serve.py:90 _handler → _Worker.run|test_continuous_batch.py|
|I13|批量推理|已有 Engine 多候选|离线文件与独立 seed|scripts/text_inference.py:50 batch → generate → ContinuousBatch.tick|batch.jsonl|
|I14|Logprobs 输出|连续路径仅贪心|按请求配置和 RNG|nanochat/request_sampling.py:80 draw → nanochat/engine.py:202 _sample_next_token|test_text_suite.py|
|I15|多候选回答生成|已有 Engine 多候选|离线文件与独立 seed|scripts/text_inference.py:50 batch → generate → ContinuousBatch.tick|batch.jsonl|
|I16|结构化 JSON 输出|通用结构约束未接入|仅格式判分|eval/text_probes.py:115 score|约束解码 NOT_VERIFIED|
|I17|生成长度控制|已有|默认保留|nanochat/engine.py:425 generate_steps → _sample_next_token|test_engine.py|
|I18|随机种子独立控制|连续路径仅贪心|按请求配置和 RNG|nanochat/request_sampling.py:80 draw → nanochat/engine.py:202 _sample_next_token|test_text_suite.py|
|I19|特殊 Token 控制|已有|默认保留|nanochat/engine.py:425 generate_steps → _sample_next_token|test_engine.py|
|I20|上下文超限处理|已有|默认保留|nanochat/engine.py:425 generate_steps → _sample_next_token|test_engine.py|
|I21|KV Cache|已有|分块缓存回归|nanochat/continuous_batch.py:224 tick → nanochat/engine.py:28 KVCache|test_continuous_batch.py|
|I22|GQA KV Cache|已有|分块缓存回归|nanochat/continuous_batch.py:224 tick → nanochat/engine.py:28 KVCache|test_continuous_batch.py|
|I23|Prefix Cache|已有|指定作用域复用|nanochat/engine.py:425 generate_steps → restore|inference_correctness.json|
|I24|Paged KV Cache|缺少页表后端|未实现|nanochat/flash_attention.py:544 flash_attn_with_kvcache|仍需连续张量|
|I25|KV Cache Pool|逐次分配|可选容量分桶与预算|nanochat/continuous_batch.py:171 _cache → _release|memory_profile.json|
|I26|KV Cache Quantization|已有独立参考路径|未混入连续池|nanochat/quantization/cache.py:61 store_quantized|test_quantization_native.py|
|I27|Continuous Batching|同位置分组|按 token 轮转，异长分组|nanochat/continuous_batch.py:224 tick → _advance|test_token_budget_and_pool|
|I28|Chunked Prefill|已有|分块缓存回归|nanochat/continuous_batch.py:224 tick → nanochat/engine.py:28 KVCache|test_continuous_batch.py|
|I29|Dynamic Batching|同位置分组|按 token 轮转，异长分组|nanochat/continuous_batch.py:224 tick → _advance|test_token_budget_and_pool|
|I30|变长序列批处理|同位置分组|按 token 轮转，异长分组|nanochat/continuous_batch.py:224 tick → _advance|test_token_budget_and_pool|
|I31|CUDA Graph|主链覆盖有限|保留 eager|nanochat/engine.py:425 generate_steps → nanochat/flash_attention.py:115 resolve_attention_backend|加速 NOT_VERIFIED|
|I32|torch.compile|主链覆盖有限|保留 eager|nanochat/engine.py:425 generate_steps → nanochat/flash_attention.py:115 resolve_attention_backend|加速 NOT_VERIFIED|
|I33|FlashAttention|可选依赖|SDPA 实测，FA2 缺失|nanochat/flash_attention.py:115 resolve_attention_backend|test_kv_cache_gpt.py 跳过|
|I34|Kernel Fusion|主链覆盖有限|保留 eager|nanochat/engine.py:425 generate_steps → nanochat/flash_attention.py:115 resolve_attention_backend|加速 NOT_VERIFIED|
|I35|Speculative Decoding|贪心验证和回滚已接入|无兼容实训权重，随机推测未支持|nanochat/engine.py:516 generate_steps → nanochat/mtp_decode.py:44 verified_tokens|test_mtp_decode.py|
|I36|MTP Decode|贪心验证和回滚已接入|无兼容实训权重，随机推测未支持|nanochat/engine.py:516 generate_steps → nanochat/mtp_decode.py:44 verified_tokens|test_mtp_decode.py|
|I37|Prefill/Decode 调度|同位置分组|按 token 轮转，异长分组|nanochat/continuous_batch.py:224 tick → _advance|test_token_budget_and_pool|
|I38|显存预算管理|逐次分配|可选容量分桶与预算|nanochat/continuous_batch.py:171 _cache → _release|memory_profile.json|
|I39|动态 Token 预算|同位置分组|按 token 轮转，异长分组|nanochat/continuous_batch.py:224 tick → _advance|test_token_budget_and_pool|
|I40|缓存命中率统计|逐次分配|可选容量分桶与预算|nanochat/continuous_batch.py:171 _cache → _release|memory_profile.json|
|I41|FP32 推理|已有|CPU/CUDA FP32，CUDA BF16|eval/text_suite.py:40 load → nanochat/checkpoint_manager.py:729 build_model|evaluation_summary.json|
|I42|FP16 推理|已有独立路径|未纳入新能力矩阵|eval/precision_compare.py:276 run → compare_logits|NOT_VERIFIED|
|I43|BF16 推理|已有|CPU/CUDA FP32，CUDA BF16|eval/text_suite.py:40 load → nanochat/checkpoint_manager.py:729 build_model|evaluation_summary.json|
|I44|FP8 推理|已有独立路径|未纳入新能力矩阵|eval/precision_compare.py:276 run → compare_logits|NOT_VERIFIED|
|I45|INT8 推理|已有独立包|直接加载及校验|eval/text_suite.py:40 load → nanochat/quantization/artifact.py:100 load|test_quantization_native.py|
|I46|INT4 推理|已有独立包|直接加载及校验|eval/text_suite.py:40 load → nanochat/quantization/artifact.py:100 load|test_quantization_native.py|
|I47|MX 低精度推理|已有独立路径|未纳入新能力矩阵|eval/precision_compare.py:276 run → compare_logits|NOT_VERIFIED|
|I48|CPU 推理|已有|CPU/CUDA FP32，CUDA BF16|eval/text_suite.py:40 load → nanochat/checkpoint_manager.py:729 build_model|evaluation_summary.json|
|I49|单 GPU 推理|已有|CPU/CUDA FP32，CUDA BF16|eval/text_suite.py:40 load → nanochat/checkpoint_manager.py:729 build_model|evaluation_summary.json|
|I50|多 GPU 推理|未部署多卡|单卡环境|nanochat/runtime_consistency.py:64 validate_runtime_signature|NOT_VERIFIED|
|I51|独立推理权重加载|已有独立包|直接加载及校验|eval/text_suite.py:40 load → nanochat/quantization/artifact.py:100 load|test_quantization_native.py|
|I52|模型导出一致性验证|已有独立包|直接加载及校验|eval/text_suite.py:40 load → nanochat/quantization/artifact.py:100 load|test_quantization_native.py|
|I53|Checkpoint 完整性验证|已有清单|保留校验|nanochat/checkpoint_manager.py:729 build_model → load_checkpoint_with_tokenizer|test_checkpoint_manager.py|
|I54|推理与训练 Logits 一致性|分散检查|同权重前向对照|scripts/text_inference.py:76 validate|inference_correctness.json|
|I55|不同注意力后端一致性|可选依赖|SDPA 实测，FA2 缺失|nanochat/flash_attention.py:115 resolve_attention_backend|test_kv_cache_gpt.py 跳过|
|I56|CLI 命令行推理|已有|交互未复测|scripts/chat_cli.py:133 main → nanochat/inference.py:34 load_inference_model|NOT_VERIFIED|
|I57|HTTP 推理接口|已有原生服务|保留 NDJSON|scripts/chat_serve.py:90 _handler → _Worker.run|test_continuous_batch.py|
|I58|流式 Token 输出|已有原生服务|保留 NDJSON|scripts/chat_serve.py:90 _handler → _Worker.run|test_continuous_batch.py|
|I59|请求取消|已有原生服务|保留 NDJSON|scripts/chat_serve.py:90 _handler → _Worker.run|test_continuous_batch.py|
|I60|请求排队|已有原生服务|保留 NDJSON|scripts/chat_serve.py:90 _handler → _Worker.run|test_continuous_batch.py|
|I61|请求超时管理|异常可能取消全部|超时、行级隔离与致命退出|scripts/chat_serve.py:37 run → nanochat/continuous_batch.py:224 tick|test_text_suite.py|
|I62|单请求异常隔离|异常可能取消全部|超时、行级隔离与致命退出|scripts/chat_serve.py:37 run → nanochat/continuous_batch.py:224 tick|test_text_suite.py|
|I63|TTFT 首 Token 延迟|有基础耗时|固定长度和分位数、活跃显存|scripts/text_inference.py:169 profile → ContinuousBatch.tick|inference_benchmark.json|
|I64|TPOT 单 Token 延迟|有基础耗时|固定长度和分位数、活跃显存|scripts/text_inference.py:169 profile → ContinuousBatch.tick|inference_benchmark.json|
|I65|Prefill 吞吐|有基础耗时|固定长度和分位数、活跃显存|scripts/text_inference.py:169 profile → ContinuousBatch.tick|inference_benchmark.json|
|I66|Decode 吞吐|有基础耗时|固定长度和分位数、活跃显存|scripts/text_inference.py:169 profile → ContinuousBatch.tick|inference_benchmark.json|
|I67|P50/P95/P99 延迟|有基础耗时|固定长度和分位数、活跃显存|scripts/text_inference.py:169 profile → ContinuousBatch.tick|inference_benchmark.json|
|I68|并发压力测试|仅 SSE 压测|适配原生协议，未做外部压测|eval/online_bench.py:109 main → native_metrics / stream_metrics|test_native_in_process、test_infer_bench.py|
|I69|长时间稳定性测试|无长稳态结论|短时重复|scripts/text_inference.py:169 profile|NOT_VERIFIED|
|I70|推理显存泄漏检测|有基础耗时|固定长度和分位数、活跃显存|scripts/text_inference.py:169 profile → ContinuousBatch.tick|inference_benchmark.json|
|I71|本地服务与在线压测协议统一|仅 SSE 压测|适配原生协议，未做外部压测|eval/online_bench.py:109 main → native_metrics / stream_metrics|test_native_in_process、test_infer_bench.py|
|I72|推理性能回归门禁|已有部分 A/B|可配置抖动与资源阈值|scripts/text_inference.py:275 performance_gate|performance_gates.json|

MMLU、ARC、GSM8K、HumanEval 的已有任务类分别在 eval/mmlu.py:8、arc.py:8、gsm8k.py:38、humaneval.py:47。C-Eval、CMMLU、MATH、BBH 复用 eval/prepare.py:16 convert 和 eval/strict_run.py:88 fixed；IFEval 与 LongBench 的证据检查位于 eval/strict_evidence.py:55/37。新矩阵仅为缺数据任务清点状态，已有独立任务仍用原入口。HellaSwag 以续写 token 平均对数似然、TruthfulQA MC1 以总对数似然排序，仅有合成适配器单测。无正式分数，不执行生成代码。

## 适用性

- nanochat/flash_attention.py:544 要求连续 K/V；当前保留完整 gather 和增量 scatter。没有新增页表内核、物理块共享、引用计数或写时复制。池命中仅代表重用分配，既有前缀缓存单独核对。
- nanochat/mtp_decode.py:44 已执行真实目标验证及拒绝回滚，Engine 有单请求贪心接入。experiments/cached_mtp_acceptance.py:17 和 mtp_decode_probe.py:13 为研究入口。现有实测权重无 MTP 头，不另训草稿模型，不声称加速或随机推测分布通过。
- 动态长度、Python 状态和缓存对象会改变捕获条件。本轮沿用 eager SDPA，不将图捕获、编译或融合设为默认。只有一张物理 GPU，跨卡一致性、3090、A800、PyTorch 2.5.1 和 NCCL 未验证。
- 普通模型走原 checkpoint_manager，量化模型直接装载 manifest 校验过的打包张量。W8/W4 为权重压缩并解包计算。压缩率不代表原生整数核吞吐。现有量化 KV 不与新增连续池混用。
