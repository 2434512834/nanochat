# 训练运行模式

BASE、SFT 和 RL 入口支持 `--training-mode auto|single|multi`，默认 `auto`。直接启动选择单设备运行时；有效的 `torchrun` 多进程环境选择分布式运行时。`single` 拒绝进程组环境，`multi` 要求完整的 `WORLD_SIZE`、`RANK`、`LOCAL_RANK`，并检查本地 CUDA 设备编号。单进程设置 `--training-mode multi` 不会自动创建额外进程。

```sh
python -m scripts.base_train --training-mode single --compute-dtype bfloat16
torchrun --standalone --nproc_per_node=2 -m scripts.base_train --training-mode multi --compute-dtype bfloat16
```

`nanochat/training/dispatcher.py` 只解析启动契约并选择引擎。`nanochat/engines/single_gpu/` 初始化单设备，不导入 DDP 或 NCCL。`nanochat/engines/multi_gpu/` 绑定 `LOCAL_RANK`，初始化 NCCL；原有显式 CPU expert parallel 使用 Gloo。GPU Profile 仍负责硬件能力与优化策略，不能选择训练进程模式。模型、数据、优化器、精度与 checkpoint 格式继续由现有共享模块维护。

## 训练与恢复的职责划分

| 模块 | 职责 |
| --- | --- |
| [训练命令行](../scripts/training_cli.py) | BASE、SFT 参数定义和三个阶段的设备、注意力后端、训练引擎选择 |
| [RL 参数](../scripts/chat_rl_config.py) | GSM8K 的采样、优化器和训练参数 |
| [训练运行时](../nanochat/training/) | 精度策略、随机状态快照、GPU 时间预算、SFT 和 RL 的恢复证据校验 |
| [检查点管理](../nanochat/checkpoint_manager.py) | 保存与读取分片、发布元数据、校验模型与优化器 |
| [阶段采样](../nanochat/training_routes/sampling.py) | 读取阶段样例、校验采样计划和抽样 |

BASE、SFT、RL 的训练循环分别保留在各自的 `main()` 中。BASE 和 SFT 的 Muon 动量调度有不同的收尾规则。其他脚本仍可调用 `compute_init`，旧的训练辅助模块继续导出随机状态、预算和恢复接口。

单卡验证与多卡验证的范围见[发布验收](release-audit.md)。
