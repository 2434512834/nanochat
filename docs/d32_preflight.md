# D32 单卡预检

## 修改前记录

基线为 main 和 origin/main 的 ce79ee0。已包括 SwiGLU、架构隔离和原生消融，保留现有未跟踪实验、备份、云端权重。已阅读 regression-audit-policy、调用链、DSA、LCCC、优化及 SwiGLU 审计资料。云端 sw-src 的前轮变更清单与当前基线相符。使用 A100 40 GiB、Python 3.11.10 既有环境。限时 30 分钟预检，禁止长训。

1. 目标是复现 ampere.sh a100 → launch_text → formal_cycle → training_cli → model_scale → GPT → DSA → MuonAdamW → BASE 评估、存档和恢复。Native 32 层，宽 2048，Q/KV 均 16，SwiGLU 5504，BF16，2048 上下文，每步 262144 输入。仅诊断执行差异，不改默认架构和训练目标。
2. 已核实默认独立文档、DSA Top-128 和分块重算。默认微批 1 每层 128 个查询块，单次更新约 52 万个前向块，另有反向重算。整段 torch 路径是否更快、选键是否一致，以及 Muon 堆叠是否超显存待验证。风险包括掩码梯度、跨文档可见性、非有限值、Muon 分组与缓存、数据顺序、异步生命周期和归约次序。
3. 预计增补 scripts/d32_*、tests/test_d32_*、runs 预检配置及 docs 验收数据。必要时只在确认根因后为优化器增加可选分片执行，不动历史状态布局。核对数据字节、归一化去重、实际词表、参数和计算量，按完整预算区分单层核对、微批诊断与完整更新。对比 FP32、BF16、梯度、更新和中断恢复，禁止把不支持的内核算作成功。
4. 预算先验按约 12 GFLOPs/token、312 TFLOPs/s 峰值计，每步理论下界约 10 秒。假设端到端 MFU 为 8% 至 28%，12 组筛选加最终配对至少 790 步，约 8 至 28 小时，未计启动、评估与存档。分块瓶颈可能进一步延长时间。完整矩阵与长训放行独立判断。

## 预检结论（2026-12-24）

**正式训练 BLOCKED。** 显存余量和独立 CUDA FP32 轨迹两项 FAIL。冷步吞吐仅为 PROVISIONAL，精确续训未验完。没有选出最佳后端，没有改变正式默认值。云端 GPU 测试在 10:29:57 UTC 前结束，退出前设备为 0 MiB、0%，未关闭租用实例。没有改 Python、依赖、密码、历史检查点或发布远程提交。

### 实际配置和数据

- 云端 Linux，NVIDIA A100-SXM4-40GB，40960 MiB，SM80，支持 BF16。驱动 535.216.03，PyTorch 2.9.1+cu128（构建 CUDA 12.8），Python 3.11.10。空闲时无其他计算进程，GPU 35–36°C、约 25.8 W、SM 210 MHz、显存 1215 MHz。Xeon Silver 4210，可见 40 逻辑 CPU，配额约 5 核，内存约 62.44 GiB。/hy-tmp 128 MiB 直接顺序读写约 1.6 / 2.2 GB/s，不能外推至大检查点。
- 从 `bash runs/ampere.sh a100 --plan --no-teacher` 解析正式 BASE。Native，32×2048，Q/KV 16/16，每头 128，DSA top-128、gap 4，Dense SwiGLU 5504，RoPE，Muon + AdamW，独立文档，位置不重置，FIM 0.1。词表 32768，参数 1,762,000,986，估算 11,779,965,072 FLOPs/token。MFU 按模型估算与 312 TFLOP/s 计算，未精算 DSA 选键与访存。没有将 Plain、GQA-4 或小模型用于性能替代。
- 云上下载[魔搭 OmniData/LCCC](https://modelscope.cn/datasets/OmniData/LCCC) 的 `raw/LCCC-base-split.zip`。按官方拆分，逐对话换行拼接，以 val、test、train 优先级做归一化精确去重。训练 6,820,506 → 6,819,450，验证 20,000 → 19,996，测试 10,000 → 9,997。训练分片单独训练 BPE，seed 42。压缩包、分片和词表摘要见 [lccc.json](d32_metrics/lccc.json) 和 [checks.json](d32_metrics/checks.json)。这是中文对话预检快照，未完成近重复、正式多阶段数据治理或通用能力评估。云端数据在 `/hy-tmp/nanochat-check.98DGH8EX/d32-ce79/base`，词表在同级 `run/tokenizer`。
- **仅供复现的候选**见 [d32_preflight.json](../runs/d32_preflight.json)。SDPA Auto，整段 torch DSA，micro 1 × 2048 × 累积 128，BF16，分块 4，Compile 和 CUDA Graph 关闭，保留预取。沿用正式 131072 步学习率计划，网格暂停只跑 1 或 2 步，验证间隔由 500 改成 1。原始基线使用 standard 和未分块 Muon。两项同时变更的整机预演只查容量。没有将二者合并计算提速。

### 真实问题与改动

|级别|发现与处理|剩余风险|
|---|---|---|
|P0|原始 D32 仅优化器更新即 OOM。单卡按完整矩阵分块，保持全局裁剪、单矩阵正交化、动量形状及延迟回写|恢复后实测余量仅 638 MiB，低于 4096 MiB。分配器和设备占用不能混用|
|P1|FP32 分块后首步产生微小差异，三步独立演化后标量更新越界。末尾单矩阵增加独立占位通道，避免单矩阵乘路径|误差缩小但仍越界，4 层可整除对照也失败，不能仅归因于尾块。禁止正式启用|
|P1|连续对照外层超时，BASE 会处理终止信号，预取进程有独立会话|已核实并停止本次子进程，释放本次临时回放目录。下次需为存档、摘要和退出预留独立预算，检查子进程退出|
|P2|指标导出最初读取 timings，BASE 实际记录 phases_s|已更正导出字段。原始 events 文件保留原样，阶段时间另从日志记录到 checks|

改动链路为 `scripts/training_cli.py` 的 base_parser → `scripts/base_train.py` 的参数校验、恢复冻结和优化器赋值 → `nanochat/optim.py` 的 MuonAdamW 校验和更新。历史缺省 chunk=0，用户配置冻结块大小，未修改模型 SHA 或状态布局。非零值限制为单卡 Muon、每次 1–2 步的预检，拒绝 1 和非法值。仅在私有梯度栈上暂存回写，不改 p.grad。没有引入额外模型权重。新增六个 d32 脚本分别处理数据、配方与容量、SDPA、数值、恢复对照及指标。云上训练使用尾块补齐前版本，D32 本次分组可整除 4。收尾时追加的预检入口限制、参数报错、导出字段和两种测试参数化仅做静态检查，未在时限后重跑。

### 单变量诊断

1. 同一 D32 初始化、种子 42、合成梯度 randn × 1e-5，仅变 Muon 批量。原始申请额外 1.34 GiB 失败，allocated / reserved 为 39,248,931,328 / 41,578,135,552 B。chunk 4 完成一次，1.089 s，梯度范数 0.419772，峰值 29,512,264,192 / 30,553,407,488 B。原始值是失败前峰值，不能据此宣称节省比例或吞吐收益。
2. 固定第 1 步 D32 权重和 2031 个有效目标，单次 BF16 冷微批前反向，standard / torch 耗时 23.562 / 1.675 s，CE 同为 10.2717027664，梯度范数 2.36715341 / 2.36715317，无缺失或零梯度。logits、逐 token CE 相对 L2 分别为 9.90e-5、1.32e-8。抽查 0、15、31 层，最高梯度相对 L2 为第 15 层 index_k 的 0.007264。恢复后 323 个二维参数更新范数全部有限且非零，三层 Gate 更新 L2 约 0.052666、0.052670、0.052671。尚无两个后端整步更新的分层配对。[原始数值](d32_metrics/numeric.jsonl) · [逐矩阵更新](d32_metrics/updates.json)
3. [SDPA 原始算子与 CUDA 内核](d32_metrics/sdpa.jsonl) 来自 DSA 形状及可导偏置探针，未跟踪整步所有调用。gather 的 Auto 实际走 Math，整段 Auto 实际走 Efficient。每格为十次前反向的平均毫秒，两个布局处理的查询数不同，不可横向相除。

|布局|Auto|强制 Flash|强制 Efficient|强制 Math|强制 cuDNN|
|---|---:|---|---:|---:|---|
|gather 查询块|2.143|不支持|不支持|2.047|不支持|
|整段|2.992|不支持|2.986|11.094|不支持|

外部 FA2 包未安装，FA3 社区版有 v1 缓存，当前 DSA 入口要求 SDPA，外部两者均 SKIP，未比较快慢。未做强制回退冒充。独立文档限制 CUDA Graph。微批 2/4/8、Compile、融合 CE、稀疏 LM Head、激活重算、优化器融合、BF16 转换、预取与锁页传输等单变量对照均未完成。

### 完整步与验收表

候选栏按首次启动第 1 步 / 另起进程恢复第 2 步排列，两步使用相邻数据。[训练事件](d32_metrics/events.json) 与 [约每秒一次的设备采样](d32_metrics/gpu.csv) 覆盖这两步。CSV 按服务器 UTC+8 记录，列为时间、GPU %、设备显存 MiB、温度 °C、功率 W、SM MHz、显存 MHz。吞吐只含前向、反向、累积和更新。无稳态样本，不存在已验收的最优方案。原始基线因独立优化器 OOM 未再跑完整步。

|指标|原始基线|预检候选|变化|验收|
|---|---:|---:|---:|---|
|参数量|1,762,000,986|1,762,000,986|0|一致|
|估计 FLOPs/token|11,779,965,072|11,779,965,072|0|同估算口径|
|输入 Token/s|—|6683.58 / 6268.78|—|未配对|
|有效 Token/s|—|6493.99 / 6062.96|—|未配对|
|有效 Token/GPU 小时|—|23,378,376 / 21,826,655|—|按单步换算，不含 I/O 等开销|
|有效目标 / 输入|—|254708 / 262144、253537 / 262144|—|未验证跨方案一致|
|步时 s|—|39.222 / 41.817|—|冷步|
|P50、P95、吞吐 CV、配对胜率|—|—|—|样本不足|
|GPU 利用率|—|97.36% / 93.68%|—|仅观察|
|MFU|—|25.23% / 23.67%|—|估算|
|进程峰值 allocated MiB|—|28081.54 / 32158.73|—|仅观察|
|进程峰值 reserved MiB|—|37240 / 39778|—|仅观察|
|更新窗口设备采样峰值 MiB|—|35892 / 40322|—|采样可能漏峰|
|采样余量 MiB|—|5068 / 638|—|FAIL|
|GPU 均功耗 W|—|226.70 / 241.36|—|仅观察|
|SM MHz、最高温 °C|—|1397、69 / 1371、68|—|仅观察|
|CPU 占用|—|首进程约 1.016 核 / 未单测|—|含启动和存档|
|训练 CE|—|10.397512 / 10.305724|—|有限|
|验证 BPB|—|4.001429 / 3.984839|—|初始 4.017820，未配对|
|冷启动 s|—|17.169 / 138.603|—|恢复含加载 27.965、恢复优化器 49.905|
|首次验证 s|—|45.543 / 39.473|—|进程内首次|
|完整存档耗时|—|未拆分|—|发布时标至事件 42.487 / 42.307 s，非纯写盘|
|精确续训|—|能恢复，未逐位验完|—|BLOCKED|

验证集每次 19,996 文档、2,651,628 计分字节，验证摘要及模型配置 SHA 一致。连续组第 1 步打印 CE 10.397512、BPB 4.001429，与另一组打印精度一致。外层对照在 760 s 到期，未获得连续第 2 步，无法确认参数、优化器、LR、RNG、数据位置、累积边界和 Loss 逐位一致。回放脚本只比较完整更新边界，校验文件清单和各自发布 ID，跨运行排除发布 ID 和经过时间。没有中途保存半个累积窗口。两个冷步无法检验 BPB 退化上限 0.005、多种子波动、长期稳定性或中文能力。

### 回归与风险

- 云端 CPU 批次 138 通过、1 失败、9 跳过。失败来自测试把 AdamW 原地裁剪也判作错误，修正后定向 6 通过、1 CUDA 跳过。CUDA 批次 43 通过、1 失败。最终独立轨迹定向 7 通过、1 失败。另一个每步重置相同权重和状态的诊断 8 通过。各批次重叠，不累加。
- CUDA FP32 三层小模型，rtol 1e-5、atol 1e-6，比较 logits、逐 token 损失、梯度、更新和优化器状态，含重载。独立轨迹 backout_lambda 更新绝对误差从 3.666e-6 降到 1.997e-6，相对误差 2.246e-5，仍失败。未分块对未分块控制通过。相同起点诊断支持误差逐步传播的解释，尚无独立高精度参考确认具体算子。保留严格失败用例。
- 九类回归检查如下。未对无改动路径给出通过结论。

|风险|范围与结果|
|---|---|
|CUDA 异步及生命周期|单卡私有栈回写、原始梯度检查和真机预取已跑，未做跨流压力测试|
|数值稳定|非法块、末块 NaN 拒绝通过，FP32 轨迹 FAIL，BF16 单批有限|
|训练正确性|BASE 有效目标非零、矩阵有更新。MID/SFT/RLVR 没有接入新选项，未测|
|采样与上下文|未改生成和截断，未做生成回归|
|KV 与注意力|DSA 定向测试和内核探针，未改推理 KV，未重测服务|
|存档恢复|恢复更新已跑，严格对照未完成，旧档缺省静态检查|
|数据与分词|分片摘要、去重、词表和固定验证数据已检查，未完成跨方案顺序和全文档泄漏审计|
|分布式与优化器|单卡分块，禁用多卡分块，未跑多卡|
|性能与质量|原始更新 OOM，候选安全余量 FAIL，未做稳态配对|

### 复现入口

在同版本 Linux 虚拟环境从仓库根目录执行。下列为分阶段命令，须用全新目录并分别安排预算。云端原始 step 1 位于临时路径 `/tmp/nanochat-d32-ce79-12490/base_checkpoints/d32-whole-m1-c4`，实例回收后不保证持久。不要覆盖历史检查点。回放临时盘需要容纳多份 D32 存档。

```bash
export NANOCHAT_TRAIN_PYTHON="$(command -v python)"
export TORCH_COMPILE_DISABLE=1 NANOCHAT_DTYPE=bfloat16
D="$(mktemp -d)"
export NANOCHAT_BASE_DIR="$D/run"
bash runs/ampere.sh a100 --plan --no-teacher > "$D/plan.json"
python -m scripts.d32_lccc "$ARCHIVE" "$D/base"
python -m scripts.tok_train --dataset-path="$D/base" --vocab-size=32768 --seed=42
python -m scripts.d32_sdpa
# 两个独立诊断。第一项在本卡预期 OOM
python -m scripts.d32_preflight "$D/plan.json" --optimizer-only --chunk=0
python -m scripts.d32_preflight "$D/plan.json" --optimizer-only --chunk=4
# 独立终端采样，完成后停止
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,temperature.gpu,power.draw,clocks.sm,clocks.mem --format=csv,noheader,nounits -l 1 > "$D/gpu.csv" &
sampler=$!
python -m scripts.d32_preflight "$D/plan.json" --data "$D/base"
CK="$NANOCHAT_BASE_DIR/base_checkpoints/d32-whole-m1-c4"
python -m scripts.d32_metrics "$CK" "$D/gpu.csv"
kill "$sampler"
python -m scripts.d32_numeric "$CK" --data "$D/base" --plan "$D/plan.json"
# 下项需要额外预算，恢复组和连续组各用临时目录
python -m scripts.d32_compare "$D/plan.json" "$D/base" "$NANOCHAT_BASE_DIR" "$SCRATCH" "$D/replay"
# 在恢复组副本清理前，可另开终端传入已保存两步的检查点目录
python -m scripts.d32_numeric "$TWO_STEP_CK" --updates
unset NANOCHAT_DTYPE
CUDA_VISIBLE_DEVICES="" python -m pytest -q tests/test_d32_preflight.py tests/test_optimizer_gradient_policy.py tests/test_optimizer_numeric_audit.py tests/test_dsa.py tests/test_swiglu_budget.py tests/test_matrix_optimizer.py tests/test_launch_text.py tests/test_formal_plan.py
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m pytest -q tests/test_d32_preflight.py
```

下一轮先定位分块导致的首次差异、降低恢复显存峰值并重做 N=2 双进程对照。原始基线须先在同一张容量足够的卡上完整跑通，再做每组 3 次、每次 5 步预热和 10 步计时的筛选，最终 5 对交替、每次至少 20 步且满 120 s。以候选约 40 s/步粗算，790 步约 8.8 GPU 小时，未含编译、评估、存档以及较慢基线。未获新预算前不运行矩阵。
