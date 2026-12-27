# GDN + QSA 优化审计与验收

## 1. 修改摘要与基线

本次保留默认 `legacy`。项目为 `2434512834/nanochat`，测试基线是本地 `main` 的 `7c9120f44ef08c61942351e6d560dddda5559208`，与当时本地跟踪的 `github/main` 一致。开始时工作树已有修改，包括 QSA 顺序池化、查询块合并、其他注意力、审计和串行实验相关文件。A 对照保留这些改动。未重置工作树、未提交、未启动正式训练。

修改前按 [防复发规范](regression-audit-policy.md) 核对入口、历史审计及风险。目标是消除逐查询展开 KV 和重复反传，减少索引中间量，控制缓存生命周期。验收顺序为旧实现定向回归与 CUDA 定位、选择结果与梯度对照、训练恢复和推理边界、真实后端 A–F 计时、全仓回归与复核。主要风险是分数并列时换序、跨文档可见性、尾块错位、原子累加误差、缓存污染及配置摘要变化。

修改前在 WSL 运行 `python -m pytest -q tests/test_gdn_qsa.py tests/test_qsa_ordered_pooling.py tests/test_qwen4_qsa_training_modes.py`，16 项通过。对单层原始 CUDA BF16 路径做 1 次预热、3 次 CUDA Event 诊断。B=1、4 个 Q 头、2 个 KV 头、头宽 64、预算 128，2,048 Token 的前向耗时 46.71 / 51.64 / 54.08 ms，反向 48.02 / 48.30 / 53.78 ms，峰值约 218 MiB。512 Token 峰值约 173 MiB。2,048 Token 中一次记录到 32 次排名、32 次紧凑索引构造、8 次主注意力及反向中的 8 次重放。当次排名约 13.27 ms，构造索引约 18.40 ms，主注意力约 15.30 ms，重放约 14.37 ms。这是带 Python 调度的单层定位样本，与下文独立 Kineto 内核累计时间及整模型吞吐量口径不同。

### 原实现审计

| 检查项 | 发现与处理 |
|---|---|
| 全量掩码 | 旧短序列、部分 4060 专用整序列路径会构造全量偏置，packed 的 GPT 入口还可能构造整张文档掩码。显式 reference 保留稠密对照。显式 compact、Triton 和优化选择器改用分段 ID 和小块路由。|
| 索引点积 | 每个查询仍需看到所有组的打分候选。分块限制峰值，未实现次二次的全局检索。|
| KV 访问 | 原 compact 的高级索引为多个查询反复物化所选 K/V。新内核直接按位置读取，在一个程序内复用同组 KV 头。不同查询仍可能重复读相同地址。|
| 排序 | 原稳定选择在短行做完整排序，长行用阈值及同分计数。独立查询的排序不可直接共享。重计算可能再做一次排序。新路径做局部 Top-K 和有序合并。|
| 精度转换 | 保留索引 FP32 点积、原分组池化次序、GDN 状态精度。新内核用 FP32 累加。较大 GQA 分组用张量核时，概率和分数导数会转至激活精度参加乘法。|
| 启动数 | 旧路径多次启动 gather、重复、mask、SDPA 及重放。新内核合并 QK、在线 softmax 和 AV。索引点积及跨块归并仍有独立启动。|
| 重计算 | 原主注意力为节省显存重放，选择器也按形状和确定性策略重放。新反向保存归一化统计量和输出，按索引重算块内概率。选中分数反向保存选中位置及前向 ReLU 符号。|
| 稀疏性 | reference 为稠密带掩码。compact 只对已选 Token 做注意力，但先 gather。Triton 仅访问所选块或位置，屏蔽无效地址。|
| 缓存 | 旧 KV 预分配上限，分组索引通过拼接增长，单步 GDN 构造新状态。新增连续分页、完整组追加和双缓冲，扩容需要短时并存新旧页。|
| 执行阶段 | 实测训练 GDN 为 FLA。缓存 Prefill 为 chunk_delta，单步 Decode 为 scan。QSA 独立选择主核和索引，不把外层 sdpa 标识当成内层执行证据。|

## 2. 影响范围与使用方式

| 文件（相对仓库根目录） | 变化及调用关系 |
|---|---|
| `nanochat/attention/config.py`、`nanochat/model_config.py`、`nanochat/training_routes/architecture.py`、`scripts/model_scale.py` | 统一选项、互斥校验、命令行、GPTConfig 和异构架构规模预览。默认项不写入规范化模型摘要。|
| `nanochat/attention/qsa.py`、`qsa_triton.py` | GPT → QwenSparseAttention.forward → _mask 或 _cached_parts → _select_compact → _compact_indices → _attend_selected 或 _fused_attention。支持逐位置和四 Token 块的同一内核，带自定义反向。|
| `nanochat/attention/qsa_index.py`、`qsa_index_triton.py` | 保留 _rank 对照。select_groups、_rank_tiles、_score_topk、_SelectedScores 处理稳定选择、分片及稀疏梯度。|
| `nanochat/attention/flashinfer_qsa.py`、`inference_kernels.py` | 复用独立实验的 sparse_forward BSR 接口。训练不使用推理包装器。|
| `nanochat/attention/gdn.py`、`qsa_cache.py`、`nanochat/engine.py`、`nanochat/continuous_batch.py` | KVCache、QSAPages、GDN._scan、前缀恢复、动态批次汇集与拆分、实际持有内存去重。|
| `nanochat/gpt.py`、`nanochat/training_routes/rotary.py`、`nanochat/distributed/planning.py`、`nanochat/gpu_profiles/graph.py` | GPT.forward 文档分段、缓存布局校验、grow_rotary_cache 增量生成、训练容量估算和图地址保护。|
| `nanochat/quantization/cache.py`、`nanochat/multimodal/fusion.py` | 透传缓存布局。拒绝叠加不兼容的量化或另一种扩容策略。|
| `scripts/base_train.py`、`scripts/chat_sft.py`、`nanochat/attention_report.py`、`nanochat/runtime_consistency.py` | 训练前扩容，BASE 预检、首步实际分层后端、checkpoint 记录及跨 rank 摘要校验。|
| `scripts/chat_cli.py`、`nanochat/inference.py`、`nanochat/checkpoint_manager.py`、`nanochat/context_policy.py` | 校验原 checkpoint 后，允许只对新建 eval 模型修改执行设置。更换执行设置后不沿用旧的超长上下文证据，保留原有较小限制。|
| `scripts/bench_qsa.py`、`scripts/qsa_profile.py` | 独立进程验证、观测执行后端、计时与单层内核归因。|
| `tests/test_qsa_{backends,index,triton,cache,base_resume}.py`、`tests/test_runtime_consistency.py` | 精度、缓存、位置、文档、回放、旧配置、恢复和多进程防回归测试。|

审查了 `fla_train.py`、`sparse_cuda.py`、`indexed_train.py`、`selection.py`。保留原 FLA 训练实现和 PyTorch 稳定选择，沿用已有索引访存、FP32 scatter 及按位置解同分的设计。既有 DSA 内核约束等长和头布局，MQA 内核针对单 KV 头，不能直接覆盖有历史前缀、GQA、微块尾部和索引梯度代理的组合。没有新增独立 C++/CUDA 编译依赖。

### 开关与边界

CLI 使用连字符，配置文件和模型元数据使用同名下划线字段。BASE 断点恢复从原模型配置继承。chat_cli 省略时继承 checkpoint，布尔项支持 `--no-...`。推理覆盖限原生混合模型，不允许修改预算、维度或训练恢复参数。

| 开关 | 默认 | 含义 |
|---|---|---|
| `--qsa-attention-backend` | legacy | reference、compact、triton（逐位置）、triton-block（块首址加三尾槽）、flashinfer（仅无梯度 eval）。融合由枚举选择。|
| `--qsa-index-backend` | legacy | tiled 为点积后分片，triton 融合 ReLU、多头求和、缩放、可见性及块内 Top-K。|
| `--qsa-index-tile` | 512 | 按索引组计，非默认值需 tiled 或 streaming。Triton 单片最多 4,096 组。|
| `--qsa-streaming-topk` | 关 | 分片保留候选再合并，按原绝对位置优先。|
| `--qsa-selected-backward` | 关 | 分数反向只计算选中组。离散 reference graph 仍无索引代理梯度。|
| `--qsa-compact-indices` | 关 | 最终路由 ID 转 int32，长度必须小于 2³¹。|
| `--qsa-index-reuse` | 关 | 同一次 forward 内共用偏移，在允许时就地复用 ReLU 缓冲。跨请求不复用候选。|
| `--qsa-paged-cache` | 关 | 每页 128 Token，连续存储按需扩容，GDN 单步双缓冲。|
| `--qsa-dynamic-rope` | 关 | 从 min(128, T) 开始，按需增长并仅计算新位置。保留原物理上限 10T 和独立的服务长度限制。|

显式 reference 拒绝紧凑选择选项。流式或融合选择要求 stable，优化打分不支持 multiscale。外部 autocast 会被优化选择器拒绝。自定义位置策略与本次动态 RoPE 互斥。Triton 主核要求 NVIDIA SM80+、1–16 个 Q 头共用一个 KV 头、头宽不超过 256、FP32/BF16/FP16，同设备且偏移受 32 位约束。严格确定性训练不能使用原子累加的 Triton 主核。FlashInfer 仅用于 CUDA BF16/FP16 无梯度非严格推理。所有可选内核按需导入，失败显式中止。

分页限定在推理同一 CUDA 流上，拒绝缓存图捕获。用 `model.kv_cache_options()` 初始化 KVCache。硬容量预算模式预留获准的 KV，不承诺约束所有模型工作区。reset 保留 Token 存储并清空辅助状态。前缀复制和请求分叉拥有独立存储。并发服务使用单一所有者的 ContinuousBatch。同一模型的动态 RoPE 缓存推理不允许跨 CUDA 流。未启用近似检索、KV 量化、KV 压缩或跨层共享，未加入无实现的占位开关。

### 复杂度

设输入长度 T，键组槽数 S，完整组预算 K，主头数 H、维度 D，索引头数 I、维度 d，查询片宽 Q，键侧归并片宽 W。连续输入 S=⌈T/4⌉，packed 为保留每个文档的独立分组，最坏填充到 T。缓存只提交完整组，未完成的 0–3 个 Token 单独可见。

- 全局点积仍为 O(B·T·I·S·d)。保留每个查询片的完整键宽，避免变更 GEMM 几何导致 TF32 或归约次序在重复键上改变 Top-K。点积临时量 O(B·Q·I·S)，流式后处理约 O(B·Q·(W+K))。未启用选中反向时，自动求导还可能保留跨片中间状态。选中反向有 O(B·T·I·K·d) 有效乘加，仍需初始化和归并完整键梯度。
- 稳定排序短行最坏 O(S log S)，流式每片局部选择后最多合并 2K 个候选，片数增多会增加启动次数。融合保留 FP32 分数位并用较早位置解同分。
- 主注意力从稠密 O(B·T²·H·D) 降为 O(B·T·(4K+3)·H·D)。旧 compact 已具有稀疏计算量。新内核去掉逐查询 KV 展开，块元数据约 O(B·T·(K+3))。反向仍保存输出和归一化统计量。每步 Decode 的索引搜索仍随上下文线性增长。
- Token KV 按有效 QSA 层及 KV 头数线性增长。连续页几何扩容允许摊销线性复制，但单次迁移仍为 O(T)。索引缓存按完整组存储，GDN 每层状态与序列长度无关。

## 3. 九类历史风险

| 风险 | 关联及检查 | 结果与限制 |
|---|---|---|
| CUDA 异步与生命周期 | 侧流稀疏读写、缓存流归属、动态图地址、CUDA Event、无效槽注入非有限值 | 定向通过。单 GPU BASE 已真实回放一次训练图。分页缓存拒绝图捕获。|
| 数值稳定性 | FP32/BF16 参考、重复位置累加、单可见 Token 的零导数、有限性、梯度和 AdamW 更新 | 在下述容差内。Triton 反向不承诺逐位确定性。|
| BASE、MID、SFT、RLVR | CPU BASE 两次累积、每步 56 个有效标签、GPU BASE 4 步、SFT 预扩入口及全仓测试 | BASE 已实跑。未用本配置实跑 MID、SFT、RLVR 训练。|
| 采样、生成与上下文 | 真实 chat_cli 两种路由贪心输出、长度边界、覆盖配置后旧验证失效 | 定向通过。合成模型不能验证长上下文质量。|
| 缓存与推理 | 首次 Prefill、不同切块、1/多 Token、页边界、坏槽、失败重试、重置、前缀复制、动态批次 | 定向通过。未测试并发多 GPU 服务。|
| Checkpoint、数据完整性、恢复 | 旧摘要、严格加载、SIGTERM 保存、恢复不重复传入参数、优化器与 RNG 比对、禁止训练覆盖 | CPU 逐位通过。GPU 另做容差回放。|
| 数据管线与分词器 | 本地 tokenizer 快照、不同 train/val Parquet、监督数及消费轨迹 | 定向通过。未改分词算法、数据发布流程或真实语料。|
| 分布式与优化器 | BASE 配置摘要、跨 rank 错配、两进程 Gloo 及 AdamW/Muon 状态 | CPU 定向通过。未验证多卡 NCCL。|
| 性能与代码质量 | 独立子进程、A–F、显存分项、实际调用路径、Ruff 和变更空白检查 | 有训练收益，也有推理退化。未完成非 QSA 架构的独立性能等价证明。|

## 4. 开发中发现的问题

| 编号 | 级别 | 问题及原因 | 处理和复查 |
|---|---|---|---|
| 01 | P1 | 键维直接切 GEMM 会变更 BLAS 算法，重复键跨片时可能交换名次 | 保留整行点积几何。测同分、8,705 组、单列尾片、Top-1、BF16 和显式 FP32 顺序。|
| 02 | P1 | CPU BF16 分组头在 4D 和 5D SDPA 的派发不同，初次梯度差约 0.00415 | 显式 reference 与 compact 统一分组表达。保留原 BF16 绝对容差 0.002 并重测。|
| 03 | P1 | 只给 gather 结果加负无穷无法隔绝其他文档 NaN | 优化 compact 在读取前替换掩蔽地址，Triton 直接屏蔽加载。污染槽和跨文档扰动测试通过。|
| 04 | P1 | 训练图回放可能仍指向增长前的 RoPE 表，多个独立请求也可能跨流读未完成表 | BASE/SFT 先扩容，图保留原表引用。动态 RoPE 的缓存请求绑定同一模型的单一 CUDA 流，跨流测试在写前拒绝。|
| 05 | P1 | 旧长上下文证据只记录外层 SDPA，无法证明被覆盖的内层后端。扩容传入过期前缀可能丢历史 | 更换执行设置后收紧运行时限制，拒用旧长上下文证据。迁移前核对已提交长度。|
| 06 | P2 | 动态 RoPE 可能让刚建的前缀快照因 buffer 身份变化而失效。量化与分页冲突原先到调度后才报错 | 保存版本前扩容，调度器在接收请求前拒绝不兼容组合。|
| 07 | P2 | 初测新组完成时触发 JIT，旧 matrix 的 F 组第 4 个新 Token 出现约 985–1,781 ms 离群 | 冷启动记录独立保留，正式计时前用临时缓存预热整条解码序列。|
| 08 | P2 | FlashInfer 0.6.12 本地 JIT 的编译器和头文件不匹配 | 导入和实际 BSR 调用均尝试过。未获得可用结果，不进入测速或推荐。|

## 5. 测试与实跑环境

使用 Windows 工作区的 WSL Linux 环境，在隔离的 Linux 快照中运行 Python 3.12.3、PyTorch 2.9.1+cu128、CUDA 12.8、Triton 3.5.1、fla-core 0.6.2、flash-attn 2.8.3、nvidia-ml-py 13.615.71、rustbpe 0.1.0、tiktoken 0.11.0、pytest 8.4.2。单张共享 RTX 4060 Ti 16 GB，SM 8.9。用现有本地包和缓存补充测试环境，不修改仓库依赖。FlashInfer 0.6.12 本地可导入 BlockSparseAttentionWrapper，首次缺 nvcc，临时工具链 nvcc 13.2 与可用 CUDA 头不匹配，实际 BSR JIT 中止。未绕过版本检查。

- 性能前完整 QSA 定向运行 `python -m pytest -q --tb=short tests/test_qsa*.py tests/test_gdn_qsa.py tests/test_runtime_consistency.py`，99 项通过。后续加入 CLI、缓存保护用例。
- 途中冻结的全仓快照执行 `python -m pytest -q --tb=short`，共 7,012 项，6,917 通过、61 跳过、9 失败、25 设置错误，耗时 2,004.18 秒。初次收集所缺的测试依赖已从本地离线包补齐。下列复测覆盖全部 34 项失败或设置错误。没有修改原测试、断言、容差或 Dynamo 重编译上限。
- `tests/test_acceptance_script.py` 两项因快照没有默认 .venv 路径失败。显式指定 `NANOCHAT_4060_PYTHON=$(which python)`，与 4 项新增回归合跑 10 项全通过。两项 mock FA3 解析与强制离线环境冲突。单独取消进程中的 HF_HUB_OFFLINE 和 TRANSFORMERS_OFFLINE，`test_attention_backend_audit.py` 与 `test_fa3_offline_resolution.py` 合计 8 项通过，使用测试内的模拟解析器。
- 全仓快照排除了 outputs，导致 14 项缺本地 tokenizer、11 项缺已有实验训练行。仅补回对应本地输入，在隔离目录重跑 `tests/test_serial_model.py tests/test_serial_panels_v2.py`，44 项通过。
- 全仓长进程出现 `FailOnRecompileLimitHit`，其中 `test_sparse_lm_head.py` 3 项、`test_training_stability.py` 2 项。用原设置分别在新进程运行整个模块，28 和 7 项均通过。单进程累计重编译问题仍在，全仓最终版本没有单次全绿记录。
- 另跑 `python -m pytest -q --tb=short tests/test_sft_trajectory.py tests/test_chat_sft_core.py tests/test_chat_sft_offline.py tests/test_distributed_plan.py tests/test_distributed_plan_recovery.py tests/test_sft_recipe_resume.py`，129 项通过、5 项跳过。共享工作区的 `tests/conftest.py` 后来增加了进程级浮点设置恢复，未改动该文件。在原工作区用最新配置重跑上面的 QSA、GDN 和运行一致性专项，103 项通过。各批次有重叠，不累加为总数。
- 最终代码快照的 29 个测试文件合计 **604 通过，0 失败，0 跳过**，用时 61.48 秒。完整参数如下。对选定文件做 Ruff 检查和 Windows Git 变更空白检查，均通过。

```bash
python -m pytest -q --tb=short \
  tests/test_qsa*.py tests/test_gdn_qsa.py tests/test_qwen4_qsa_training_modes.py \
  tests/test_qwen4_gdn_norm_reference.py tests/test_qwen4_attention_formula.py \
  tests/test_runtime_consistency.py tests/test_continuous_batch.py tests/test_engine.py \
  tests/test_context_policy.py tests/test_context_eval.py tests/test_rotary_modules.py \
  tests/test_gpu_profiles.py tests/test_graph_single.py tests/test_inference_qkv.py \
  tests/test_inference_weights.py tests/test_checkpoint_manager.py tests/test_checkpoint_faults.py \
  tests/test_chat_cli.py tests/test_quantization_native.py tests/test_quantization_runtime.py \
  tests/test_attention_architectures.py tests/test_mla.py tests/test_dsa.py tests/test_attention_gqa_audit.py
```

### 真实入口

CPU FP32 使用 `test_qsa_base_resume.py` 调用真实 BASE，以 4 层、宽 64、4Q/2KV、上下文 32、两次累积、分文档重置位置、compact + tiled + streaming + 选中反向运行。连续 4 步和第 2 步 SIGTERM 保存再恢复 2 步，每一步的数据消费、完整梯度、权重、优化器、调度、RNG、checkpoint 摘要及最终验证相同。每步有效标签为 56，Loss 依次为 5.573412、5.564961、5.545689、5.536449，梯度范数为 2.083906、2.012660、2.048486、2.107472。第 2 步起逐步核对索引 Q、K 及输出投影权重确实更新。

GPU BASE 使用本地测试 tokenizer 和不同的合成 train/val Parquet，4 层 BF16，启用 F 组。3 步预热后实际完成 CUDA Graph 第一次前反向回放，checkpoint 的 GDN 0–2 层为 fla，QSA 第 3 层为 triton-block，索引为 triton。日志平滑 Loss 从 5.578684 到 5.455718，验证 BPB 从 8.048484 到 7.757661，状态 complete，溢出 0。第一次更新包含约 28.39 秒编译，不用于稳态速度对比。

```bash
# 在空的 NANOCHAT_BASE_DIR 和对应的 NANOCHAT_DATASET_DIR 内准备测试 tokenizer、train、val 后执行
python -m scripts.base_train --device-type=cuda --attention-backend=sdpa --compute-dtype=bfloat16 --depth=4 --aspect-ratio=64 --head-dim=64 \
  --attention=gdn+qsa --qsa-kv-heads=2 --qsa-budget=128 --qsa-attention-backend=triton-block --qsa-index-backend=triton \
  --qsa-index-tile=1024 --qsa-streaming-topk --qsa-selected-backward --qsa-index-reuse --qsa-compact-indices --qsa-dynamic-rope --qsa-paged-cache \
  --full-sequence-backend=fla --window-pattern=L --max-seq-len=512 --device-batch-size=1 --no-independent-documents \
  --total-batch-size=512 --num-iterations=4 --packing-buffer-size=8 \
  --eval-every=4 --eval-tokens=512 --core-metric-every=-1 --sample-every=-1 --save-every=2 \
  --cuda-graph=on --compile-projection=off --compile-rmsnorm=off --model-tag=smoke
python -m scripts.chat_cli --source base --model-tag smoke --step 4 --device-type cuda \
  --attention-backend sdpa --inference-dtype bfloat16 --prompt "Which number follows 123?" \
  --max-new-tokens 8 --temperature 0 --tools off --json
```

对同一份第 4 步 checkpoint，再传入 `--qsa-attention-backend=legacy --qsa-index-backend=legacy --qsa-index-tile=512 --no-qsa-streaming-topk --no-qsa-selected-backward --no-qsa-index-reuse --no-qsa-compact-indices --no-qsa-dynamic-rope --no-qsa-paged-cache`。两次真实 chat_cli 分别观察到 triton-block/triton 与 compact/legacy，单步 GDN 均为 scan。两次得到相同的 8 个贪心 Token ID `[32, 48, 49, 50, 51, 52, 53, 54]`。

## 6. 数值、梯度与恢复

- 测试覆盖 FP32 与 BF16、GQA、逐位置/块模式、Top-K 顺序及选中 Token、文档隔离、因果性、未完成块、不同 Prefill 切块、多步和逐步 Decode、旧模型摘要及严格加载。完整模型对照的 FP32 绝对/相对容差为 2e−5 / 1e−4，BF16 为 0.002 / 0.03。刻意注入屏蔽槽的非有限数值仅用于隔离测试。
- 每个 A–F 测速进程先验证相同权重下 T−2、2、1 三段缓存末位 logits 和首次 AdamW 更新。BF16 门限为 logits 绝对 0.003、相对 0.03，Loss 绝对 0.002，完整梯度相对 L2 0.03，参数增量相对 L2 0.10。梯度范数在裁剪前记录，梯度向量在上限 1 的裁剪后取样，所有首步范数均小于 1。42 个主样本中最大 Loss 差及这些位置的最大 logits 差均为 0，最大相对梯度差 7.18e−5，最大单元素差 1.53e−5，最大相对更新差 3.12%。AdamW 对近零梯度的符号变化敏感。
- 另用 [四步 CUDA 轨迹脚本](../outputs/qsa_ab_01a2b2c0/trajectory.py) 在最终代码上比较 A/F 和 F 连续 4 步对 F 的 2+2 步。后者用内存序列化保存模型配置与摘要、权重、AdamW、CPU/CUDA RNG 和数据生成器状态，独立于 BASE 的磁盘恢复测试。两组每步的输入和 RNG 均相同。下表为四步中的最大偏差。moments 合并一阶及二阶张量，权重误差以完整权重向量为分母。

| 比较 | Loss 绝对差 | 梯度相对差 | 更新量相对差 | moments 相对差 | 权重相对差 | 8 步贪心 |
|---|---:|---:|---:|---:|---:|---|
| A 对 F | 3.34e−6 | 0.420% | 3.65% | 0.371% | 3.23e−5 | 相同 |
| F 对 F 恢复 | 1.91e−6 | 0.391% | 2.33% | 0.297% | 1.25e−5 | 相同 |

独立的两次 F 在恢复前已经存在浮点差异，不能把后续全部偏差归因于序列化。GPU 结果支持短程容差内一致性。严格逐位恢复仍应使用已验证的确定性路径。未验证长期收敛、真实任务质量或与生产 Qwen4 的速度差距。

进一步把 GPU BASE 第 2 步的模型、优化器、元数据和 tokenizer 快照复制到隔离目录，用相同数据路径执行 `python -m scripts.base_train --device-type=cuda --model-tag=smoke --resume-from-step=2`，未再次传入 QSA 开关。恢复进程继承三层 FLA、triton-block 和 triton 索引，使用隔离预热然后实际回放 CUDA Graph。加载两份第 4 步磁盘 checkpoint 并校验完整性，模型配置摘要、精度策略、训练调度、数据加载状态、累计数据指标、RNG、溢出计数相同。验证 BPB 为 7.75766129 和 7.75766212。全部 3,603,490 个权重的相对 L2 差 2.03e−6，最大绝对差 1.19e−5。以连续训练第 2 到 4 步的净更新为分母，差异为 0.0872%。优化器 state 中 3,866,180 个张量元素的相对 L2 差 2.83e−6。独立 AdamW 的 [逐步轨迹](../outputs/qsa_ab_01a2b2c0/trajectories.csv) 与这次磁盘恢复分别统计。

## 7. 性能对照

### 测量口径

主表共 42 个进程结果。每种长度每组 1 个独立进程，固定顺序 A、F、B、E、D、C。未达到每组 10 个独立进程的优选口径。WSL 上同时存在其他训练及回归负载。小幅差异以及单个速度排名不能视为稳定收益。

| 组别 | 主注意力 | 索引 | 缓存 |
|---|---|---|---|
| A | legacy 实际为 compact | legacy | 固定 |
| B | triton-block | legacy | 固定 |
| C | compact | triton + 1,024 组分片、流式合并、选中反向、int32、复用 | 固定 |
| D | legacy 实际为 compact | legacy | 连续页 + 动态 RoPE |
| E | triton-block | 同 C | 固定 |
| F | triton-block | 同 C | 同 D |

C 组还会在读取前处理掩蔽槽，并走连续输入的简化池化，所以它体现的是整套索引路由开销。D 组训练时没有 KV，应主要视为 RoPE 和运行波动对照。未测试近似 G 组。

固定模型为 4 层（3 GDN + 1 QSA）、宽 256、4Q/2KV、头宽 64、词表 512、预算 128、batch 1。模型种子 42，GPU 合成输入种子 43，输入顺序及长度相同。所有位置都有 next-token 标签，输入和有效 Token/s 相等。为首步即验证非零索引梯度，诊断模型将注意力输出投影另以标准差 0.02 初始化。AdamW fused，学习率 1e−4，衰减 0.01，裁剪 1。基准使用 eager BF16，禁用外部 autocast，未启用 4060 专属整序列快捷分支或 CUDA Graph。真实 BASE 的默认初始化、优化器及图执行另测。

| 长度 | 训练预热 | 训练计时步数 | 每进程有效训练 Token（计时） | Prefill 次数 | 计时 Decode 步数 |
|---|---:|---:|---:|---:|---:|
| 512 / 2,048 | 100 | 100 | 51,200 / 204,800 | 100 | 32 |
| 1,024 / 4,096 | 10 | 20 | 20,480 / 81,920 | 20 | 24 |
| 8,192 / 12,288 | 2 | 5 | 40,960 / 61,440 | 5 | 16 |
| 32,768 | 1 | 2 | 65,536 | 2 | 8 |

训练计时包含前后向、梯度裁剪、优化器。推理重新初始化相同权重。Prefill 每次新建缓存并只输出最后 logits。先用临时缓存做 1 次 Prefill 和 Decode 步数加 1 的完整预热。正式缓存先走 1 个未计时 Token，然后重复喂同一固定 Token，不含采样和分词。Decode 因此不反映第一次跨页、复制与动态 RoPE 增长的成本。测量容量是 2T 加计时 Decode 步数。

CUDA Event 统计步时，Token/s 为每步 Token 数除以平均步时。报告的标准差使用样本标准差，CV 为标准差除以均值。单进程主表中的 CV 为进程内步时波动，最高训练 CV 约 27.3%，Decode 约 75.6%。峰值使用阶段内 `max_memory_allocated`，含模型、输入和该阶段存活张量，不含 CUDA 驱动与空闲保留池。CPU 为进程时间除以墙钟时间，GPU 为计时结束后最近一个 NVML 整卡采样窗口，包含其他工作负载。CUDA Event 时间与主机墙钟可能有差别，原始值均保留。

### 训练输入和有效 Token/s

| 长度 | A | B | C | D | E | F | F 对 A |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 10,940 | 12,956 | 10,311 | 9,924 | 11,698 | 13,403 | +22.5% |
| 1024 | 15,896 | 22,248 | 16,130 | 16,446 | 16,128 | 17,887 | +12.5% |
| 2048 | 17,596 | 36,144 | 19,262 | 18,844 | 22,140 | 22,294 | +26.7% |
| 4096 | 22,441 | 36,599 | 22,069 | 24,177 | 45,401 | 44,020 | +96.2% |
| 8192 | 13,649 | 21,138 | 14,802 | 13,267 | 34,796 | 33,953 | +148.8% |
| 12288 | 13,524 | 26,990 | 11,935 | 10,941 | 30,604 | 35,963 | +165.9% |
| 32768 | 11,091 | 25,787 | 11,726 | 12,429 | 21,006 | 20,654 | +86.2% |

### Prefill / Decode，单位 Token/s

| 长度 | A | B | C | D | E | F |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 24,484 / 166.8 | 16,729 / 111.9 | 24,230 / 197.8 | 23,254 / 138.9 | 22,960 / 147.6 | 30,868 / 225.6 |
| 1024 | 24,536 / 141.1 | 27,675 / 122.3 | 26,670 / 150.5 | 26,009 / 152.8 | 26,094 / 156.8 | 24,989 / 161.6 |
| 2048 | 23,690 / 85.1 | 31,852 / 189.8 | 33,258 / 156.4 | 21,786 / 65.8 | 29,370 / 149.0 | 27,892 / 152.3 |
| 4096 | 23,796 / 179.0 | 36,482 / 165.0 | 35,793 / 170.6 | 33,958 / 173.9 | 40,944 / 142.8 | 37,710 / 103.5 |
| 8192 | 32,220 / 230.3 | 42,095 / 131.9 | 27,901 / 155.6 | 33,467 / 232.1 | 34,662 / 182.4 | 36,070 / 161.7 |
| 12288 | 33,987 / 122.9 | 45,408 / 260.3 | 20,911 / 110.8 | 28,497 / 137.7 | 31,281 / 202.0 | 29,184 / 115.9 |
| 32768 | 26,843 / 113.4 | 45,495 / 216.4 | 19,704 / 173.3 | 34,204 / 216.4 | 21,354 / 141.8 | 21,052 / 147.7 |

### 训练峰值显存 MiB 和步时 ms

| 长度 | A | B | C | D | E | F | A → F 平均步时 ± 标准差 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 243.6 | 99.2 | 241.4 | 243.0 | 97.0 | 96.4 | 46.8 ± 9.1 → 38.2 ± 9.1 |
| 1024 | 276.1 | 137.0 | 267.5 | 275.0 | 128.5 | 127.3 | 64.4 ± 8.3 → 57.2 ± 10.2 |
| 2048 | 355.1 | 228.2 | 321.1 | 353.8 | 194.6 | 192.8 | 116.4 ± 18.6 → 91.9 ± 23.6 |
| 4096 | 554.6 | 448.7 | 420.3 | 549.1 | 314.8 | 309.3 | 182.5 ± 31.6 → 93.0 ± 11.8 |
| 8192 | 556.1 | 555.9 | 555.5 | 547.1 | 558.6 | 549.5 | 600.2 ± 40.7 → 241.3 ± 36.4 |
| 12288 | 802.4 | 803.3 | 801.6 | 787.9 | 805.4 | 789.9 | 908.6 ± 82.9 → 341.7 ± 34.2 |
| 32768 | 2027.0 | 2023.9 | 2024.7 | 1991.1 | 2030.5 | 1994.5 | 2,954.5 ± 528.4 → 1,586.5 ± 193.1 |

12,288 Token 下 A → F 的训练显存降低 1.56%，计时区间墙钟 4.53 → 1.65 秒，进程 CPU 99.6% → 103.7%，最近 GPU 样本 90% → 55%。在 2,048 Token 训练时，A → F 从 355.1 降至 192.8 MiB，降低 45.7%。长序列中其他层、投影和训练状态也会主导全模型峰值，不能按局部 KV 临时量降幅推算整模型显存。

### 缓存存储明细

12,288 Token，容量 24,592。下表单位为字节，按实际底层存储去重，含备用页及工作区。RoPE 属于模型，取解码结束时大小。每项观测另有 516 字节其他状态。

| 阶段 | 组 | Token KV | 索引与尾部 | GDN 状态 | RoPE |
|---|---|---:|---:|---:|---:|
| Prefill | A | 12,591,104 | 393,216 | 210,432 | — |
| Prefill | F | 6,291,456 | 393,216 | 210,432 | — |
| Decode 后 | A | 12,591,104 | 393,984 | 215,040 | 15,728,640 |
| Decode 后 | F | 12,582,912 | 786,688 | 430,080 | 3,145,728 |

Prefill 的 Token KV 减少约一半，来源是延后预留容量。跨页后几乎回到 A 的 Token KV 占用，页中空位和双缓冲还会增加索引及 GDN 开销。按相同有效长度计算，完整 Token 的 K/V 数量和 dtype 未改。路由 ID 压缩不会减少每个已缓存 Token 的 K/V 字节。

### 实际内核和组件时间

独立采集单层训练前向和反向，输入为随机激活，包含投影及选路，不含 GDN 和优化器。下表毫秒为有归属的 Kineto CUDA 核时间和，排除拷贝及 memset。反向包含重放，重放列是其中的子项。索引总计还包括点积、路由和归并。计时与 profiling 分开，不能直接从表中计算端到端吞吐。12 个单层样本的未匹配启动数均为 0。

| 长度/组 | 总启动 | 索引总计 | 单独打分 | 单独 Top-K | 融合打分与 Top-K | 主核前向 | 主核反向 | 其中重放 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 A | 1,012 | 0.203 | 0.152 | 0.052 | — | 2.957 | 6.544 | 2.873 |
| 512 F | 564 | 0.151 | — | — | 0.014 | 0.100 | 0.328 | 0 |
| 2,048 A | 3,529 | 1.092 | 0.643 | 0.449 | — | 9.958 | 23.534 | 8.959 |
| 2,048 B | 1,754 | 1.014 | 0.596 | 0.418 | — | 0.385 | 1.425 | 0 |
| 2,048 C | 3,814 | 0.681 | — | — | 0.125 | 9.480 | 23.291 | 8.441 |
| 2,048 D | 3,529 | 1.179 | 0.715 | 0.464 | — | 10.249 | 24.000 | 9.161 |
| 2,048 E | 1,783 | 0.666 | — | — | 0.119 | 0.377 | 1.388 | 0 |
| 2,048 F | 1,783 | 0.733 | — | — | 0.137 | 0.412 | 1.515 | 0 |

F 的 `_qsa_indexed` 每个层样本启动两次，覆盖前向和反向。`_score_topk` 在 512 和 2,048 分别启动 8 和 32 次。这两个长度的索引组数都小于 1,024，内核采样没有覆盖跨片归并。融合时间不能拆成独立打分及 Top-K，空项表示不可拆或不适用。更长序列有端到端时间，没有逐核剖析。全名和启动次数见 [内核列表](../outputs/qsa_ab_01a2b2c0/kernels.csv)，完整计时见 [单层剖析](../outputs/qsa_ab_01a2b2c0/profiles.csv)。

### 证据和复测命令

[逐组测量](../outputs/qsa_ab_01a2b2c0/measurements.csv) 记录训练和推理三阶段、时间、峰值、缓存、实际路由、CPU、GPU、正确性及摘要。[逐步样本](../outputs/qsa_ab_01a2b2c0/samples.csv) 共 3,936 条。主表只纳入 warm-short、warm-normal、warm-long、warm-extra。原始 JSON 和日志在本地实验目录中，按仓库规则忽略。主表统一使用源码摘要 `ef8deebb556945458a7a922f3fac2297b9c400d2a40ebeef4f7b8882dbd71c07`，范围由 `scripts.bench_qsa.source_digest` 定义。此后增加推理覆盖、页迁移校验、前缀与跨流保护、训练图引用和计时闭包显式绑定。最终版本另有定向验证和独立复测。旧 matrix 仅用于开发诊断，未混入本表。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m scripts.bench_qsa --output outputs/qsa-short --runs 1 --groups AFBEDC --lengths 512 2048 --steps 100 --warmup 100 --decode 32 --profile
python -m scripts.bench_qsa --output outputs/qsa-normal --runs 1 --groups AFBEDC --lengths 1024 4096 --steps 20 --warmup 10 --decode 24
python -m scripts.bench_qsa --output outputs/qsa-long --runs 1 --groups AFBEDC --lengths 8192 12288 --steps 5 --warmup 2 --decode 16
python -m scripts.bench_qsa --output outputs/qsa-extra --runs 1 --groups AFBEDC --lengths 32768 --steps 2 --warmup 1 --decode 8
```

每次使用新的输出目录。省略 `--runs` 时默认 10 个独立进程样本，隔轮反转组别顺序。默认每组训练预热和正式测量各 100 步。

### 最终代码的 2,048 Token 独立复测

最终摘要 `f422ec8ea3fb1785258cc592a96bdf186079daf207fe96669b4aa801872e78c3`。使用 3 个独立进程样本复测 A、B、F，顺序 ABF、FBA、ABF。每个进程均预热训练 100 步、再测 100 步、测 100 次 Prefill 和 32 步 Decode。表中为跨进程的 Token/s 均值 ± 样本标准差，括号为跨进程 CV。仍有其他工作负载，尤其首轮与恢复验证部分重合。这批结果独立报告，不与上方单进程主表混合。

| 组 | 训练 | Prefill | Decode | 训练峰值 MiB |
|---|---:|---:|---:|---:|
| A | 25,448 ± 2,685（10.55%） | 37,803 ± 1,407（3.72%） | 228.3 ± 19.5（8.54%） | 355.1 |
| B | 41,893 ± 694（1.66%） | 42,931 ± 994（2.31%） | 209.9 ± 45.3（21.58%） | 228.2 |
| F | 39,895 ± 2,816（7.06%） | 45,941 ± 2,626（5.72%） | 220.0 ± 7.1（3.25%） | 192.8 |

B 对 A 的训练吞吐提高 64.6%，训练峰值降低 35.7%，Prefill 提高 13.6%，Decode 降低 8.0%。F 对 A 依次为 +56.8%、−45.7%、+21.5%、−3.6%。同一长度的单次主表与本次复测中，Decode 相对排序发生变化。没有稳定证据说明融合后端对短 Decode 有利。

```bash
python -m scripts.bench_qsa --output outputs/qsa-repeat --groups ABF --lengths 2048 --runs 3 --warmup 100 --steps 100 --decode 32
```

单次复测和长序列探索的数值保存在 [补充测量](../outputs/qsa_ab_01a2b2c0/supplementary.csv) 及 [补充逐步样本](../outputs/qsa_ab_01a2b2c0/supplementary_steps.csv) 中。表内百分比按相同轮次 A 计算，上面的跨进程百分比按均值之比计算。

### 131,072 Token 的可行性测试

共享 16 GB 显卡上按 A、F、B、E、D、C 串行运行单独进程，将各进程 PyTorch 分配器上限设为 68%。使用与主表相同的冻结脚本、模型和精度。每组先通过正确性门，再各预热 1 步，计时 1 个训练步、1 次 Prefill、4 次 Decode。训练与 Prefill 只有 1 个样本，标准差和 CV 不可估计。此处使用 BF16 小模型和全监督合成序列，不代表正式长上下文训练或长文本质量验收。

| 组 | 训练 Token/s | Prefill Token/s | Decode Token/s | 训练峰值 MiB | 训练步时 ms | 梯度相对差 | 更新相对差 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 9035 | 28031 | 225.6 | 7910.8 | 14507.1 | 0 | 0.0% |
| B | 12530 | 24147 | 180.3 | 7898.3 | 10460.6 | 8.62e-05 | 1.738% |
| C | 6462 | 9330 | 116.4 | 7901.6 | 20283.2 | 1.86e-05 | 0.358% |
| D | 9702 | 29201 | 217.0 | 7766.8 | 13510.4 | 0 | 0.0% |
| E | 8216 | 10323 | 105.1 | 7924.6 | 15954.1 | 8.61e-05 | 1.739% |
| F | 7112 | 9581 | 71.9 | 7780.6 | 18430.8 | 8.61e-05 | 1.739% |

各组首步 Loss 均为 6.23844576。与 A 相比，B 的训练吞吐增加 38.7%，F 下降 21.3%。F 的训练峰值降低约 1.65%，但 Prefill 和 Decode 吞吐分别下降 65.8% 和 68.1%。D 的 Prefill 最高，A 的 Decode 最高。不能据此推断更大模型、百万 Token 训练或持续吞吐。

### 长序列索引单独计时

对 131,072 Token 前缀末尾的 64 个查询做独立 [排名对照](../outputs/qsa_ab_01a2b2c0/ranking.py)。固定 BF16 查询、转为 FP32 的组键、4 个索引头、32,768 个组、Top-32，使用同一 CUDA 设备。计入点积、打分、可见性、选择和分片合并。每个版本先预热 10 次，按正反次序交替测 6 轮，每轮 10 次。逐轮检查选中索引和选中分数，与 legacy 完全一致。

| 排名方式 | 单查询片耗时中位数 ms | 均值 ± 样本标准差 ms |
|---|---:|---:|
| legacy | 1.115 | 3.414 ± 5.636 |
| Triton，每 1,024 组一片 | 4.727 | 4.715 ± 0.049 |
| Triton，每 2,048 组一片 | 2.358 | 2.366 ± 0.029 |
| Triton，每 4,096 组一片 | 1.198 | 1.197 ± 0.017 |

legacy 首轮为 14.919 ms，已保留在 [六轮原始值](../outputs/qsa_ab_01a2b2c0/ranking.csv) 中。1,024 组分片需要 32 片，4,096 组只需 8 片。分片越窄，当前逐片启动与合并开销越高。4,096 组虽显著快于 1,024 组，仍没有超过本次 legacy 中位速度。这个测量没有覆盖整模型 4,096 组分片的训练收益。

### 其他架构的回归对照

用基准提交的 `nanochat/gpt.py` 和 `nanochat/attention/gdn.py` 构造对照，其他公共模块和本地改动保持一致。比较相同模型权重和输入，单卡 BF16、4 层、头宽 64、上下文 512，GDN 使用 FLA。只测训练前反向，不更新参数。3 个独立进程各预热 5 次，每进程交替顺序采 6 对、每次 10 步。下表步时取 18 组块均值的中位数，吞吐变化按两个中位数的比计算。原始样本保存在 [第 1 轮](../outputs/qsa_ab_01a2b2c0/other_architectures.csv)、[第 2 轮](../outputs/qsa_ab_01a2b2c0/other_architectures-2.csv)、[第 3 轮](../outputs/qsa_ab_01a2b2c0/other_architectures-3.csv)。

| 架构 | 原步时 ms | 新步时 ms | 吞吐变化 | 每进程吞吐变化 | 最大梯度相对差 |
|---|---:|---:|---:|---|---:|
| MHA | 7.473 | 8.196 | -8.83% | +0.27% / -10.94% / -3.47% | 3e-08 |
| GQA | 7.466 | 7.397 | +0.93% | -0.86% / +5.80% / -0.29% | 1.04e-05 |
| MLA | 8.610 | 8.627 | -0.20% | -1.34% / +4.37% / -0.50% | 1.29e-07 |
| DSA | 112.301 | 113.453 | -1.01% | -3.05% / -2.19% / +0.75% | 0 |
| GDN | 15.747 | 15.899 | -0.96% | -0.07% / -2.53% / -2.34% | 0 |

每对 Loss 相同，扣除静态驻留的增量峰值显存相同。MHA 两个不同模型实例之间的差异最大。复核同一 MHA 实例，固定参数和存储地址，只交换新旧 `GPT.forward`，预热各 20 步，再交替 32 对、每次 20 步。原、新步时中位数分别为 7.384 和 7.356 ms，配对吞吐变化中位数为 +0.029%，见 [同实例对照](../outputs/qsa_ab_01a2b2c0/mha_control.csv)。本条件下，未使用缓存或文档掩码的 MHA 不进入新增 QSA 分支。第二种方法未重现 8.8% 的差距。保留第一组负结果，当前样本不足以排除分配、调度和其他形状下的性能风险。

## 8. 最终结论

**PASS WITH LIMITATIONS**，适用于上述实际验证的可选代码路径。所有新增选项保持关闭。全仓单进程首次未全绿，34 项异常分组复测均通过，61 项跳过。性能结论仅适用于单张共享 RTX 4060 Ti、合成小模型和给定采样口径。RTX 3090 与 A800 没有可用实机，均未验证。FlashInfer 未通过本机工具链编译，未测 NCCL、多机、持续训练、跨请求共享物理页、正式任务准确率和百万 Token 训练。

| 需求 | 优先复测的配置 | 理由 |
|---|---|---|
| 训练吞吐、尽量少改动 | B，仅加 `--qsa-attention-backend=triton-block` | 2,048 Token 三轮均值提高 64.6%，32,768 和 131,072 Token 的训练样本也最快。需要允许非确定性原子累加。|
| 2,048 Token 训练显存紧张 | F，或仅训练时先比较 E | F 比 A 降低约 45.7% 的训练峰值。推理分页与 GDN 双缓冲无需为训练单独开启。|
| 8,192–12,288 Token 训练 | 比较 E、F 与 B | 单进程 F 相对 A 有较大提升，注意实际预算、有效监督比例及真实模型规模。|
| Decode、严格重放或不满足兼容条件 | 保持原路径 | 短序列复测未显示稳定 Decode 提升。长上下文 1,024 组流式配置存在明显退化。|
| 只需要减少预留显存 | 独立测试 `--qsa-paged-cache`、`--qsa-dynamic-rope` | 逐步分配可减轻早期预留，增长后需重新核算全部状态及迁移峰值。|

下一步优先降低长前缀选择的跨片调度成本，研究批量归并或单内核保留候选，在重复键、同分、packed 和不同 TF32 设置下继续保持精确选择。再分离首次 JIT、跨页迁移、稳定 Decode 和混合批次延迟，使用独占 GPU、真实尺寸及至少 10 个独立进程复测。没有得到用户确认前，不改变现有默认训练或推理行为。
