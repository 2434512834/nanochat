# 冗余代码修复与回归验证

## 1. 基线与范围

2026-12-26，分支 `main`，HEAD `969605f505095606950f5ed4fa35be52d92606be`。开始时工作区有 254 项修改、204 项删除、245 个未跟踪条目，含其他正在进行的工作。本次沿用已有改动，未重置、清理或推送。测试使用 WSL Linux、Python 3.10.20、PyTorch 2.9.1+cu128、RTX 4060 Ti。进程级重跑使用 Linux 临时目录的源码副本，避免运行中变更导致归档不一致。

## 2. 调用链、修改及边界

|风险|路径与处理|验收依据|
|---|---|---|
|P2 优化器恢复|LCCC 实验在 BASE 解析前把旧环境变量映射到 CLI，冲突即报错。删除对 GPT 优化器参数组的事后覆盖|比较配置、统计、各组 ns_steps、四步权重与优化器状态|
|P2 离线预检|SFT 预检继承本地数据路径、可验证任务、配方、ChatCore 和已绑定的 RL 留出检查。启动时复用同一阶段解析的配方并重读字节，变更即失败。无效配方不再触发默认训练集检查|本地路径省略续训、损坏配方、配方变更、公共任务缓存、双进程 Gloo 一致失败|
|P2 基准名称|统一大小写，复用训练侧 GQA 映射。A/B 和训练审计使用实际建模名称选择后端|CUDA 前后向、预填充、解码、拒绝未知名称|
|P2 DSA 补丁|适配当前 CLI 和 BASE 的分支上下文。仅在临时副本应用，生产入口仍拒绝 dsa-block|4097 长度四步及 2+2 对照，保留原数值阈值|
|P3 数据与公共逻辑|按阶段一次读取可验证任务各分片，仍验证未选分片哈希。保留独立的训练数据指纹和恢复校验。BASE、SFT 共用阶段计时上报|跨阶段修改未选分片必须报错，计时仅执行一次跨秩最大值归约|
|P3 推理|每组候选共享只读提示词，独立保存生成结果。RowState.current_tokens 现在按需返回列表快照，修改快照不会回写状态|终止行冻结、工具调用、重复惩罚、缓存和候选隔离|

报告列出的五处导入在本次开始时已清理。保留 FLA 的实际导入并检查三个算子可调用。两份 FlashInfer 模块标记为实验接口，未更换生产 QSA 路径。4 份现行文档更新为统一 Ampere 入口，9 份历史记录就地标注归档，保留原命令和结果。

## 3. 九类历史风险

|类别|覆盖与限制|
|---|---|
|CUDA 与异步生命周期|实卡运行默认传输模式和缓存测试，未验证所有异步预取组合|
|数值稳定|对照损失、梯度、参数、优化器和 RNG，未变更容差|
|训练正确性|BASE、SFT 微型真实入口，未进行 MID、RLVR 全链路训练|
|采样与上下文|候选终止、工具、重复惩罚、长提示词内存测量|
|KV Cache 与注意力|GQA/MHA 的 KV 头、缓存字节与 DSA 边界|
|检查点|中断、恢复、失败保护，未迁移旧的元数据不一致检查点|
|数据与分词|分片身份、未选分片损坏、配方变更、绑定分词器与重叠拒绝|
|分布式与优化器|双进程 Gloo 预检、单 GPU Muon，未验证多 GPU NCCL|
|性能与代码质量|局部测量和静态检查，未执行长期稳态吞吐或全仓测试|

## 4. 量化结果

- CPU 三步 Muon 配置的四次更新，逐步每目标损失为 5.585571、5.580972、5.571685、5.565319。优化器入口记录的梯度整体 L2 范数为 3.906373、3.906409、4.036860、3.908723。连续与恢复组的输入、随机数、梯度、模型与优化器逐步一致。
- GPU 上使用单层 FP32、SDPA、序列长度 8 的合成 LCCC 实验。连续四步和从第 2 步恢复到第 4 步的三个 Muon 组均为 3，最终模型及优化器逐字节一致，验证 BPB 均为 8.018120974。峰值分配分别为 18.09 和 18.12 MiB。四步未越过默认预热窗口。
- CUDA BF16、长度 128、5 次测量。GQA-2 和 gqa-2 的参数量均为 19,398,690，KV 为 294,912 字节，前后向峰值 148.69 MiB。MHA 为 20,971,554 参数，KV 为 1,179,648 字节，峰值 160.69 MiB。三次前后向吞吐分别约为 14,786、13,729、17,714 token/s。机器存在并发负载，不据此推断加速。
- 两阶段分别取 train/dev 时，三个 JSONL 分片的读取从 12 次降至 6 次。计数不包括清单和独立的训练指纹遍历。
- WSL 用 tracemalloc 对比 HEAD 与当前 RowState 的初始化，32,768 个提示词 token、16 个候选、21 轮。末轮峰值从 4,198,208 降至 266,088 字节，减少 93.7%，构造耗时中位数从 2.362 降至 0.122 毫秒。只测 Python 行状态，不含模型、KV、最终输出列表或端到端解码。

## 5. 复验命令

在安装项目依赖的 WSL 环境中从仓库根目录运行。GPU 复验需一张可见卡。各组有重叠，数量不相加。

```bash
export PYTHONPATH="$PWD:$PWD/tests" OMP_NUM_THREADS=2 TORCH_COMPILE_DISABLE=1
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled
NANOCHAT_RUN_LCCC_REPLAY=1 python -m pytest -q tests/test_redundancy_fixes.py
python -m pytest -q tests/test_engine.py tests/test_bench_attention_cache.py tests/test_training_stats.py
CUDA_VISIBLE_DEVICES="" NANOCHAT_RUN_SFT_TRAJECTORY=1 python -m pytest -q tests/test_sft_trajectory.py tests/test_training_optimization.py::test_recipe_restart tests/test_sft_recipe_resume.py tests/test_chat_sft_offline.py
CUDA_VISIBLE_DEVICES="" python -m pytest -q tests/test_base_four_step_resume.py tests/test_frontier_dsa_regressions.py tests/reproduce_frontier_dsa.py
python -m scripts.bench_attention --names GQA-2 gqa-2 MHA --lengths 128 --repeats 5 --out "$(mktemp)"
```

## 6. 实际验证与最终状态

|验证组|结果|
|---|---|
|新增回归，启用单卡 LCCC 启动器|15 通过，含省略本地路径的 SFT 恢复|
|CUDA 可用时的 Engine、Attention 缓存与训练统计|143 通过|
|固定源码的 SFT 轨迹、两种配方恢复和离线预检|19 通过，含双进程 Gloo|
|固定源码的 BASE、失败保护、DSA 边界、统计、离线预检及部分 SFT 轨迹和新增测试|45 通过|
|最终独立重跑本地数据路径继承和 4097 DSA 跨后端对照|2 通过|
|静态检查|相关文件 Ruff F401、F821 通过，Ampere 脚本语法、DSA 补丁适用性和变更空白检查通过。工作区混合换行，Git 检查分别使用 --ignore-space-change 和 core.whitespace=cr-at-eol。复现脚本在规范化换行的副本直接应用补丁|

首轮工作区综合测试 267 通过、56 跳过、1 失败。失败时归档器报 runs/4060.sh 在归档期间变化，固定源码后相同 DSA 恢复测试通过。首轮额外 SFT 测试 7 通过、11 失败，其中 1 项无法分配内存，10 项检测到训练与验证样本重叠。期间工作区的 SFT 测试夹具发生变化。固定副本使用区分训练和验证内容的夹具，重新验证正向恢复和故意重叠时的拒绝行为。未放宽任何数值或数据门槛。首轮跳过项未全部复跑。

**PASS WITH LIMITATIONS**。已执行的定向复验通过。未作全仓放行、跨硬件性能承诺或外部实验兼容性担保。未改写历史权重，旧实验若已保存冲突的 Muon 元数据，仍需单独核实后再恢复。
