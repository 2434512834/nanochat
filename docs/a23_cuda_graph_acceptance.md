# A23 CUDA Graph 正式训练联合验收

**BLOCKED。正式 DSA 配方无法进入当前 Graph 训练路径。** 当前仓库在两种序列长度下均有可复现的源码准入阻断。没有启动替代规模训练，正式吞吐和默认启用收益为 UNKNOWN。

## 配方恢复与准入

以仓库明确标为默认正式训练计划的 [formal_cycle.json](../runs/formal_cycle.json) 为准。Base 为 32 层、宽 2048、DSA Top-128、独立文档、SwiGLU，正式长度为 2048，单卡 microbatch 为 1，有效 batch 为 262144 tokens，原始计划 131072 步。4096 是只替换长度的派生配置，沿用相同配方和有效 token 数。单卡累积分别为 128 与 64，同一长度的 A/B 使用相同累积。仓库默认正式输出目录不存在，历史正式 checkpoint 和 tokenizer 的配对身份为 UNKNOWN。

| 长度 | A 正式非 Graph | B 编译后前反向 Graph | C 整步 Graph |
|---|---|---|---|
| 2048 | NOT_RUN，配对组未获准入 | BLOCKED，正式 DSA 使用独立文档 | NOT_RUN，Base 无整步捕获入口 |
| 4096 | NOT_RUN，配对组未获准入 | BLOCKED，同一准入条件 | NOT_RUN，Base 无整步捕获入口 |

WSL 中以实际 Base 解析器读取正式参数，构建 meta 模型，再调用生产 `graph_blocker`。两种长度均得到 `hybrid attention requires continuous input and a full-sequence backend`。SDPA、FA2 和 FA3 标签用于验证前置后端筛选后仍会触发这条条件，未实测这些后端的 CUDA 内核。正式 Base 向编译加 Graph 路径传入同一 blocker 时会报错。去掉独立文档会改变训练输入语义，因而不纳入配对。C 的 `optimizer.step()` 在捕获范围外，仓库中此前固定学习率的原型不构成正式入口。[生产准入与捕获](../nanochat/gpu_profiles/graph.py) · [Base 编译与更新路径](../scripts/base_train.py) · [原始准入输出](../outputs/a23_cuda_graph/preflight.jsonl)

当前 Base parser 的 `--cuda-graph` 默认字面值为 `on`。对这份配方，生产 blocker 会使显式手动 Graph 路径不可用；显式 A 参数为 `--cuda-graph=off`，沿用原有编译路径。因此决策是保留正式配方现有的非手动 Graph 执行，未修改全局默认值。预检没有验证 A 的编译器内部捕获行为。

## 执行记录与未运行项目

在仓库根目录的 WSL Linux 中运行以下已执行命令。它只分配 meta 张量。两种长度均得到 1,762,000,986 个参数，meta 参数共 7,048,003,944 字节；该数字不代表 CUDA 峰值或是否能完成单卡更新。

```bash
export PYTHONPATH=.:$HOME/.venvs/nanochat-fla-0.6.2
~/.venvs/nanochat-fa2-cu128/bin/python outputs/a23_cuda_graph/preflight.py
```

| 验收产物 | 状态 |
|---|---|
| 每组 3 轮、每轮 100 步，吞吐、单步、中位数与范围 | NOT_RUN |
| CUDA Event、kernel、CPU 提交、同步、GPU 利用率、初始化/编译/捕获 | NOT_RUN |
| 峰值 allocated/reserved、私有池、正式显存曲线 | NOT_RUN |
| 逐步 Loss、梯度、参数、优化器、学习率、RNG、Token 顺序 | NOT_RUN |
| 性能胜出配置 1000 步及同进程恢复至少 10 次 | NOT_RUN |

因此原始性能数据、正式显存曲线、逐步一致性数据和 checkpoint 恢复数据均没有测量文件。A22 的 GQA-2 数据依然可用于其原配置的生命周期判断，A23 不将其计入正式 DSA 门禁。[A22 数据范围](cuda_graph_memory_lifecycle_audit.md)

## 文件清单与回滚

本轮只新增本报告、`outputs/a23_cuda_graph/config.yaml`、`preflight.py` 和 `preflight.jsonl`。回滚时可移除上述审计文件，无需回滚运行代码、A22 修复、配置或 checkpoint。[配置 YAML](../outputs/a23_cuda_graph/config.yaml)
