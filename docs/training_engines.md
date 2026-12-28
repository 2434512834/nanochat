# 训练运行模式

BASE、SFT 和 RL 入口支持 `--training-mode auto|single|multi`，默认 `auto`。直接启动选择单设备运行时；有效的 `torchrun` 多进程环境选择分布式运行时。`single` 拒绝进程组环境，`multi` 要求完整的 `WORLD_SIZE`、`RANK`、`LOCAL_RANK`，并检查本地 CUDA 设备编号。单进程设置 `--training-mode multi` 不会自动创建额外进程。

```sh
python -m scripts.base_train --training-mode single --compute-dtype bfloat16
torchrun --standalone --nproc_per_node=2 -m scripts.base_train --training-mode multi --compute-dtype bfloat16
```

`nanochat/training/dispatcher.py` 只解析启动契约并选择引擎。`nanochat/engines/single_gpu/` 初始化单设备，不导入 DDP 或 NCCL。`nanochat/engines/multi_gpu/` 绑定 `LOCAL_RANK`，初始化 NCCL；原有显式 CPU expert parallel 使用 Gloo。GPU Profile 仍负责硬件能力与优化策略，不能选择训练进程模式。模型、数据、优化器、精度与 checkpoint 格式继续由现有共享模块维护。

这是渐进迁移的运行时边界。BASE、SFT 和 RL 的训练循环仍在兼容入口脚本中，尚未迁入各引擎目录；分布式训练步骤里的通信和单卡优化也尚未彻底解耦。因此目前不能宣称完成了完整的训练引擎拆分。旧 `compute_init` 保留供其他脚本调用。

当前环境缺少可运行的 Python、PyTorch 和 GPU，单卡训练、双卡及以上 DDP、checkpoint 和数值回归均为 **NOT RUN**。需在对应设备上运行这些测试后，继续迁移训练循环和专属执行策略。
