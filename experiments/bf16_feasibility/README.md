# BF16 持久化训练对照

实验使用当前 Nanochat Python 包的 GPT、参数分组和更新核。A 直接使用原生优化器。P、B、F1–F3、B+F1–B+F3 使用 BF16 持久化参数、梯度与矩，允许每次更新的 FP32 临时计算。C 和多 GPU 同步不在本轮范围内。

在 Linux GPU 环境的仓库根目录执行。云端使用 PyTorch 2.9.1 CUDA 12.8、NumPy 和 Matplotlib。

```bash
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p results/bf16-feasibility

python -m experiments.bf16_feasibility.dataset \
  /path/to/tinyshakespeare/input.txt results/bf16-feasibility/data

python -m unittest experiments.bf16_feasibility.tests.test_precision \
  > results/bf16-feasibility/tests.log 2>&1

python -u -m experiments.bf16_feasibility.run_all \
  --data results/bf16-feasibility/data --output results/bf16-feasibility

python -m experiments.bf16_feasibility.verify_resume \
  --data results/bf16-feasibility/data --output results/bf16-feasibility

python -m experiments.bf16_feasibility.summarize \
  --config experiments/bf16_feasibility/config.yaml --output results/bf16-feasibility
```

语料预处理只需一次。训练从二进制 token 文件读取数据并核验 SHA256，不需要联网。评估按长度 128 的无重叠完整窗口覆盖验证集的 9,984 个目标 token。训练指标使用固定的 8 个评估 batch。

相同输出目录下重跑 `run_all` 会跳过已完成的实验，并从最近一次验证时保存的 `latest.pt` 恢复未完成的组。修改配置或数据后应选择新的输出目录。普通 BF16 就近舍入组为 P，历史 `embedding_precision=B` 与本实验 B 无关。

## BF16 更新算术复测

使用 `config_arithmetic.yaml`，训练、回放、报告命令均传入这个配置，并为复测选择新输出目录。运行测试时设置 `NANOCHAT_BF16_TEST_CONFIG=config_arithmetic.yaml`。旧结果不覆盖。

纯 BF16 组将乘、加、除、开方、矩阵乘和归约的张量输入与输出限制为 BF16，PyTorch/CUDA 内核的内部累加精度由底层实现决定。SR 使用 BF16 TwoSum 计算加法残差，以整数随机数在两个相邻 BF16 值间选择。乘除等操作沿用默认舍入。测试通过 TorchDispatch 检查优化器步的张量 dtype。该实现使用独立的 eager 算子，吞吐包含调度与写回成本。
