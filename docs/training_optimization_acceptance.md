# 训练优化验收

## 1. 修改摘要

以 42f6db6 为基线，补齐本地冻结采样、普通会话区域权重、监督对齐、曝光分段统计、跨权重评分、低频监控及长度调度。宽度、配比和投影 CE 是隔离实验。未改正式超参数、词表、架构、推理策略或默认优化器。未启动正式训练。

## 2. 影响范围

BASE 可选调度与监控、严格模式的优化器执行、SFT 监督和本地配方、开发集分析以及离线实验。代码与选项见[逐项实现和回滚](training_optimization_implementation.md)，前置记录和参考来源见[审计](training_optimization_audit.md)。独立产物在 [计时与层诊断](../outputs/optmetrics/) 和 [轨迹及矩阵](../outputs/optevidence/)。不发布实验权重作为正式模型。

## 3. 历史问题防复发

|风险|检查及结果|未覆盖|
|---|---|---|
|CUDA 生命周期|GPU 文档边界和缓冲区复用回归，64→128 训练图两次首次回放，8 步完成|多流压力及 8192+4096 双形状图未验，后者显式禁用|
|数值与溢出|BF16/FP16 CE 三种 reduction、全忽略、加权和梯度，原有非有限值及远端溢出回归|完整 FP16 动态缩放长训及候选早算梯度的极端比例|
|训练正确性|BASE 4 与 2+2、SFT 加权 4 与 2+2，局部空批、有效目标计数和真实 LCCC 提交|MID、Preference、DPO、RLVR 未重跑全流程|
|采样与上下文|样本隔离扰动、长度分段、曝光冲突、固定题贪心评分|未验证全部随机采样与生产题库|
|KV 与注意力|GDN/QSA、DSA、稀疏与文档掩码。外部 FA2/FA3 均完成 BF16 数值和缓存验证，变长 FA2 被测文档之外 Q/K/V 梯度全零|FA3 FP16 不适用。没有多用户并发或长时间 KV 压测|
|恢复与数据身份|权重、梯度、优化器、LR、步数、RNG、输入和 packer 状态严格核对，改写数据或索引拒绝|非确定性 CUDA 默认设置存在偏差，见第 6 节|
|数据与分词|四个本地适配器，128 条 LCCC 监督，LongBench 整文编码|无正式 13K 实物复测，未实施分块|
|分布式和优化器|CPU Gloo 空秩、不同目标数，单 A800 Muon + AdamW|没有多张物理卡或 NCCL 证据|
|性能与代码质量|固定种子独立进程、计时、显存及 CV。按原文件 CRLF 使用 git -c core.whitespace=cr-at-eol diff --check|非全仓测试，未在其他硬件复测|

## 4. 本轮发现

- A 组被前一会话扰动。B/C 在 CPU FP32 GQA 上保持逐位扰动不变，和独立运行比较使用绝对 2e-6、相对 1e-5。多轮内部保留历史。默认值维持不变，独立样本应显式指定 C。
- 普通会话可以产出区域，但原 CLI 禁用加权。原配方读取内置 tasks，离线预检也要求内置数据。现可用独立配方。计划中单独 shift 的输入数 1437 和实际打包输入数 1469 不同，后者包括作为输入的结束符。已对照 [实际曝光](../outputs/optevidence/exposure.json)。
- 严格 CUDA 复测在第 3 步发现相同梯度对应不同的 Muon 二阶状态。关闭编译的对照恢复一致。将处理限制在严格模式的优化器步骤后复测成功。早期审计器误判 assistant_start、首次基准 BPB 口径以及测试文件编辑期间的收集错误均已修正并重跑，不计入通过数。矩阵首次自动选择 FA3 不可用，已增加显式后端参数并用 SDPA 重跑。

## 5. 测试结果与命令

各套件重叠，数字不能相加。Linux 云端独立副本 /hy-tmp/lifecycle.9UW8xW/opt42。T1 为 CPU 定向回归，T2 为索引及计数补测。T3 在 GPU 可见环境执行，包含 CPU 断言。T4 使用真实 A800 和 LCCC。B1 至 B4 命令见[性能实测](training_optimization_benchmark.md)四类实验。D1 至 D3 见[实现](training_optimization_implementation.md)。

|组|运行结果|
|---|---|
|T1|[早期 175 通过，11 跳过](../outputs/optmetrics/or1.log)。[补测后 176 通过，12 跳过](../outputs/optevidence/flash/facpu.log)。本组禁用 CUDA，跳过项均要求 GPU|
|T2|[25 通过](../outputs/optevidence/oacctest.log)，覆盖新索引计数、四来源、CPU 两种恢复、曝光和区域加权|
|T3|[首次 101 通过，3 跳过](../outputs/optevidence/ogtest.log)，安装 FA2 后[同组 104 通过，零跳过](../outputs/optevidence/flash/faverify.log)。算子测速前先跑了 [26 项数值与边界检查](../outputs/optmetrics/cecheck.log)|
|F2|[FA2 探针](../outputs/optevidence/flash/fa2verify.json)通过，[跨文档梯度隔离通过](../outputs/optevidence/flash/fagrads.log)，[T1 补测 8 通过](../outputs/optevidence/flash/faskip.log)|
|F3|[社区 FA3 探针](../outputs/optevidence/flash/fa3verify.json)通过，[18 项测试通过](../outputs/optevidence/flash/fa3kv.log)，含 GQA、Smear 缓存和离线预检|
|F2/F3|FA2 环境单独运行缓存与后端检查时 67 通过，14 项缺少 kernels，1 项 FA3 FP16 不适用。载入独立缓存及客户端后[扩展组 151 通过，1 项 FA3 FP16 跳过](../outputs/optevidence/flash/bothkv.log)|
|T4|[SDPA 通过](../outputs/optevidence/ort4.log)，[确定性变长 FA2 通过](../outputs/optevidence/flash/fareal.log)。分别逐位比较各自完整运行和恢复运行|
|G1|[CUDA Graph](../outputs/optevidence/graph.log) 8 步，两个形状都进入回放，分配峰值 294.82 MiB|
|D1|[128 条](../outputs/optevidence/summary_lccc.json)，监督 1995，忽略 2698，0 错误|
|D2|[32 条真实 LCCC](../outputs/optevidence/sft.log)，读/打包/反向/提交均 32，7 步，642 目标，无截断或拒绝，峰值分配 282.71 MiB，验证 BPB 3.5611|
|D3|[JSON](../outputs/optevidence/matrix.json)、[CSV](../outputs/optevidence/matrix.csv)、[Markdown](../outputs/optevidence/matrix.md)，21 条中文开发题，12 个领域，3 个阶段与步数组合。未启封最终测试|

```bash
export OMP_NUM_THREADS=1 NANOCHAT_RUN_SFT_TRAJECTORY=1 WANDB_MODE=disabled
export NANOCHAT_OFFLINE=1 HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
# T1
(export CUDA_VISIBLE_DEVICES="" NANOCHAT_DTYPE=float32; python -m pytest -q --tb=short tests/test_{training_optimization,regional_sft,sft_recipe_resume,sft_trajectory,base_four_step_resume,chat_sft_core,chat_sft_offline,document_boundaries,training_stability,reasoning_weighted_distributed,sparse_lm_head,update_diagnostics,dsa,gdn_qsa,ngram_extension,loss_eval,eval_buckets,chat_protocol,mix_calibration,exposure_audit}.py)
# 在 GPU 上补测 T1 的其他跳过项，文档边界和混合精度由 T3 覆盖
undefined
# T2
CUDA_VISIBLE_DEVICES="" NANOCHAT_DTYPE=float32 python -m pytest -q --tb=short tests/test_{training_optimization,base_four_step_resume,exposure_audit,regional_sft,sft_recipe_resume}.py
# T3
python -m pytest -q --tb=short -rs tests/test_{experimental_training,p1_chunked_softcap,document_boundaries,fa2_train,learning_audit,training_stability,ngram_extension,gdn_qsa,sparse_lm_head}.py
# T4
export NANOCHAT_WARMUP_DATA=/hy-tmp/datasets/LCCC-Base/parquet/lccc_base
export NANOCHAT_WARMUP_TOKENIZER=/hy-tmp/lccc-bpe/tokenizer
export NANOCHAT_TOKENIZER_SHA256=23ce12c79ba79270665513d6f9511faee88a4f5db9ef38522d8d08acc2d8a389
NANOCHAT_STRICT_REPLAY=1 python -m pytest -qs --tb=short tests/test_long_warmup_resume.py
# F 系列，在上述已配好分词器和数据的云端目录执行，每次换用新输出路径
(export PYTHONPATH=/hy-tmp/lifecycle.9UW8xW/fa3client
export HF_HOME=/hy-tmp/lifecycle.9UW8xW/fa3cache
python -m scripts.verify_flash --backend fa3 --output fa3verify.json
python -m pytest -q -rs --tb=short 'tests/test_kv_cache_gpt.py::test_cuda_cached_paths_match_full_prefix_with_gqa_and_smear[fa3]' tests/test_offline_preflight.py
python -m pytest -q -rs --tb=short tests/test_attention_fallback.py tests/test_kv_cache_gpt.py tests/test_offline_preflight.py tests/test_gpu_profiles.py tests/test_fa2_train.py)
python -m scripts.verify_flash --backend fa2 --output fa2verify.json
python -m pytest -q -rs --tb=short 'tests/test_kv_cache_gpt.py::test_cuda_cached_paths_match_full_prefix_with_gqa_and_smear[fa2]' tests/test_attention_fallback.py
python -m pytest -q -rs --tb=short tests/test_training_optimization.py::test_packed_fa2_no_cross_document_gradients
NANOCHAT_WARMUP_BACKEND=fa2 python -m pytest -qs --tb=short tests/test_long_warmup_resume.py
# G1，NANOCHAT_BASE_DIR 指向含该 tokenizer 子目录的新实验目录
TORCH_COMPILE_DISABLE=1 NANOCHAT_STRICT_REPLAY=1 python -m scripts.base_train --device-type=cuda --cuda-graph=on --attention-backend=sdpa --compute-dtype=bfloat16 --depth=2 --aspect-ratio=64 --head-dim=64 --attention=mha --ffn-activation=swiglu --window-pattern=L --max-seq-len=128 --device-batch-size=1 --independent-documents --length-warmup=steps:0=64,4=128 --total-batch-size=256 --num-iterations=8 --packing-buffer-size=16 --eval-every=4 --eval-tokens=256 --core-metric-every=-1 --sample-every=-1 --save-every=4 --model-tag=trajectory --dataset-path=/hy-tmp/datasets/LCCC-Base/parquet/lccc_base --model-seed=123 --data-shuffle-seed=321 --warmup-steps=2 --warmdown-ratio=.5 --weight-decay=0
# D2，使用 T4 的 full 目录作为 NANOCHAT_BASE_DIR 和 D2 的冻结文件
TORCH_COMPILE_DISABLE=1 python -m scripts.chat_sft --device-type=cuda --compute-dtype=bfloat16 --attention-backend=sdpa --model-tag=trajectory --model-step=4 --sft-sampling-recipe=../opt_lccc_plan.json --max-seq-len=256 --device-batch-size=1 --total-batch-size=256 --num-iterations=-1 --eval-every=-1 --eval-tokens=512 --chatcore-every=-1 --save-every=0 --load-optimizer=0 --min-val-examples=1 --min-val-targets=1 --min-val-task-examples=1 --isolate-conversations=1 --reset-conversation-positions=1 --loss-mode=token_weighted --region-loss-weight=end=1.25
```

## 6. 数值正确性和恢复

|场景|实际结果|
|---|---|
|[未开启严格模式](../outputs/optevidence/default.jsonl)|第 2 步尚未重启就有 1.21e-10 的梯度差。第 4 步权重最大绝对偏差 0.0871582。不能归因于恢复，也不能视为精确恢复|
|[原严格模式](../outputs/optevidence/deterministic_before.jsonl)|第 1、2 步相同。第 3 步输入、梯度、Loss 相同，Muon 二阶状态最大绝对差 1.727e-5，权重 1.454e-5。第 4 步权重差达 0.0078125|
|[修正后严格模式](../outputs/optevidence/deterministic_after.jsonl)|四步权重、优化器、梯度和 NLL 最大差均为 0，已消费数据、RNG 和加载器一致。两次独立子进程启动之间由第 2 步信号保存恢复|
|本地加权 SFT|CPU 连续四步与第 2 步发布后退出再恢复。逐步比较输入、目标、Loss Mask、文档、区域、逻辑曝光、Loss、有效数、优化器分组、权重、打包和 RNG|

T4 的四次有效目标数为 23663、23725、23524、23586。按实际计算长度记账，2048 占 24576 槽，4096 占 32768，8192 占 16384，12288 占 24576，总数 98304。8192 阶段保留 4096 尾段。初始验证 BPB 4.01012，末次 SDPA 3.90161、FA2 3.90159。后端间数值有差异，未据此判断质量优劣。测试使用仓库进程测试的模型编译替身，优化器通过真实严格模式运行。只验证短日程，未建立足够的长上下文训练量。确定性门槛为逐位相同，未另设容忍默认路径偏差的阈值。一般 BF16 性能路径不能用于要求精确复现的验收。

|开发集|正文 Nats/Token|BPB|Top-1|EM|结束|重复|主体保持|新增 / 退化|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|BASE 0|10.39960|6.23520|0%|0/21|0%|0%|0/5|—|
|BASE 4|10.32703|6.19169|0%|0/21|0%|0%|0/5|0 / 0|
|SFT 7|10.12350|6.06966|0%|0/21|0%|0%|0/5|0 / 0|

解码上限 16 Token。未通过通用中文验收。这里的开发题与之前的 276 题、未见 8 字符 256 题不同，不能替代历史验收。受控复制实验使用独立权重。

## 7. 性能对照与逐项汇总

|优化项目|原有状态|修改状态|正确性验证|训练质量|吞吐变化|显存变化|风险与恢复|是否默认启用|
|---|---|---|---|---|---|---|---|---|
|P0-01 隔离|双开关|原有功能已满足要求|T1/T2/T3、B1|受控 40/40|B −2.79%，C −0.52%|相同|A 泄漏，绑定两开关|否|
|P0-02 监督|仅结构化加权|已实现并验证|T2、D1/D2|未证实改善|未单测|未单测|区域和权重冻结|否|
|P0-03 本地配方|仅内置|已实现并验证|四来源、重启、真实 LCCC|未证实改善|未单测|离线耗主存|配方与数据 SHA 绑定|否|
|P0-04 曝光|分阶段事件|已实现并验证|T2/T3、事务撤回|防意外重复|未单测|SQLite 占磁盘|重复预算按冻结计划|否|
|P0-05 联合评估|独立报表|已实现并验证|T2、D3|21 题未过|离线|未单测|按题配对，不改权重|按需|
|P0-06 归一化|已有|原有功能已满足要求|T1/T2/T3、CPU Gloo|未改变数学定义|无训练变更|无训练变更|多卡实机未验|保持原有|
|P1-01 GAP|组级探针|实验功能，默认关闭|T4、B2|只观测|关闭整模编译|采样副本|历史入档，单设备|否|
|P1-02 Spike|非有限检查|实验功能，默认关闭|T3、T4|只告警|未单测|小窗口|需校准误报|否|
|P1-03 配比|静态校准|实验功能，默认关闭|B2、T3|三组 EM 都为 0|未比较|双模型|仅离线冻结|否|
|P1-04 长度|固定|实验功能，默认关闭|T2、T4、G1|短程 BPB 下降|未测长稳态|G1 峰值 294.82 MiB|严格重放过关，默认路径有偏差|否|
|P1-05 宽度|已有 LR 缩放|实测无收益，保留原方案|30 组网格|候选最佳 BPB 未胜出|未比较|未比较|不进入正式恢复|否|
|P2-01 线性 CE|已有分块|实验功能，默认关闭|T3、B3|算子等价，训练质量未验|算子 2.03 倍|分配 −13.05%|FP16 缩放与整训待验|否|
|P2-02 分词|已有整文|原有功能已满足要求|B4 整文复测|ID 相同|约 186 万 Token/s|Python 峰值 295464 B|未引入额外游标|沿用原有|

## 8. 最终结论

工程验证为 **PASS WITH LIMITATIONS**。正式训练推广为 **BLOCKED**。缺少 Windows、4060 Ti、3090、A100、多卡 NCCL 和正式 Regex 13K 矩阵。严格重放范围限于所测路径。配方物化、整模编译、FP16 早算梯度、长程阶段预算及完整 DoReMi 尚需额外证据。没有更改正式默认值，没有启动 D32。
