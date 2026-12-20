# Nanochat 正向优化验证记录

WSL Linux，RTX 4060 Ti，PyTorch 2.9.1+cu128。以下是局部验证，未修改训练超参数、模型权重或缓存默认值。

## 推理与前缀缓存（原行 89、90、105、126）

采用随机初始化的三层 GPT，宽度 256，SDPA，FP16，384 个共享前缀 token 和 1 个尾部 token，最多生成 3 个 token。两个作用域共用 Engine。每组 8 个请求，预热后交替开关缓存，共 12 对。以整组墙钟时间为单位，差值为开启减关闭，5000 次配对 bootstrap，区间为 95% 百分位区间。

|线程数|关闭均值 ms|开启均值 ms|差值 ms|95% 区间 ms|
|---:|---:|---:|---:|---:|
|1|50.89|51.38|+0.49|−1.97 到 +2.86|
|4|152.86|156.59|+3.72|+0.50 到 +7.54|

所有输出逐条一致。相同前缀按作用域分开缓存，重新加载状态后首次请求未命中旧数据。保留默认关闭。线程池测量涵盖 Python 调度开销，不代表 HTTP 服务或连续批处理性能。该实验没有单独测隔离或失效检查的耗时。

## 权重打包（原行 17）

随机 1024 × 1024 权重，16 行 BF16 输入，打包后落盘、重载到 CUDA 并显式调用 ATen 对应算子。字节数包含量化参数，不计文件封装。相对误差按输出差的二范数除以参照输出二范数计算。

|格式|载荷字节|相对反量化参考误差|相对原始 FP32 权重输出误差|
|---|---:|---:|---:|
|INT8|1050624|0.000014%|0.795%|
|INT4|557056|0.219%|11.948%|

通过内核一致性测试。没有测整模型质量或吞吐。INT4 的输出偏差值得在部署前单独验证。

## 训练与推理评分（原行 10、61、74、126）

现有阶段流水线测试覆盖门槛失败时阻止推进和已接受检查点复用。仅验证控制逻辑，未重新训练正式模型。

新增离线评分入口。两份报告均需覆盖同一开发集的全部 sample_id。每份 JSON 包含 model、protocol、items。每条预测提供 sample_id、visible_completion 和 finish_reason。正常结束统一映射为 eos。记录模型版本、参数规模、分词器、模板、停止条件、精度和生成预算，并在解读结果前核对这些元数据。工具校验题目覆盖并重算可见文本分数，不自动核实模型规模、训练预算或生成设置。按题组或多轮会话成组重采样，分开报告最终答案、过程和两者同时正确的比率。仅一组时不提供区间。

在 16 题开发集夹具中，把一条标准步骤回答替换为上下文超限，答案正确率从 100% 降至 93.75%，过程指标也下降。重复或缺失 ID 会拒绝比较。此次未找到与本地外部模型同规模的已训练 nanochat 检查点，尚无真实模型排名。

## WSL 复现

从项目根目录运行。最后一条命令中的路径需替换成实际开发集目录和两份预测报告。

~~~bash
export OMP_NUM_THREADS=2
.venv/bin/python -m pytest -q tests/test_kv_cache_gpt.py tests/test_cycle_gates.py tests/test_benchmark_extensions.py tests/test_reasoning_protocol.py tests/test_infer_bench.py
.venv/bin/python -m pytest -qs tests/test_positive_cuda.py tests/test_stage_training.py::test_pipeline_halts_on_failed_gate_and_reuses_accepted_checkpoint
.venv/bin/python -m pytest -q tests/test_paired_compare.py
.venv/bin/python -m eval.paired_compare DEV_DIR BASELINE.json CANDIDATE.json
~~~

三组共 75 通过，1 跳过。GPU 时间受机器负载影响，复测应避免其他工作负载。
