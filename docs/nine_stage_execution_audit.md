# 九阶段执行策略审计与定向修复

审计基线为本地 `a5cc5be`，包含此前的 QSA 配置分离。V2 附件引用的 `e8a3aaf`
用于追踪历史问题。此轮验收范围是执行策略与兼容性的定向冒烟。

## 已核对的证据

| 项目 | 证据与结果 |
| --- | --- |
| BASE 外部 FA2 Graph 捕获 | Run 4 的 RNG 捕获错误已经在 Run 5 修复，`nanochat/gpu_profiles/graph.py` 在预热和捕获使用相同容量的 packed offsets。既有 RTX 3090 证据为 3 次回放、0 次回退，29 项 Graph 测试通过 |
| BF16 严格数值 | Run 5 完整回归仍有 20 项失败，19 项外部 FA2、1 项 Sparse LM Head。本轮保留原测试、容差和已存在的后端限制。这些组合的严格数值资格仍未通过 |
| 梯度归约 | BASE/SFT/旧 RL 的阶段逻辑为优化器平均归约做目标数和 world-size 校正；native stage 的 `stage_optimizer.py` 使用 SUM 并在阶段循环应用全局分母。本轮保留各阶段原有分母、归约、裁剪与跳过条件 |
| 生命周期 | `GraphedTrainStep` 继续持有 BASE 外层捕获。后训练按训练 forward 安装编译，采样、缓存生成和验证使用原 forward。重复安装同种模式复用已装的调度器 |
| H2D | 原代码创建 side stream 与跨批次重叠分别读取环境变量。`Transfer` 现在一次解析深度和开关。默认仍可用 side stream，显式 `NANOCHAT_PREFETCH_H2D=1` 才开启跨批次预取 |
| RLVR 指标 | `stage_train.py` 的 `ops_tokens` 仍为预算估算。本轮没有采集新的 RLVR 实测生成吞吐 |

## 模式及入口

| 阶段 / 执行器 | Eager | Compile Only | 外层 Graph | Compile + 外层 Graph | Inductor Graph |
| --- | --- | --- | --- | --- | --- |
| BASE / `base_train` | 可显式选择 | 可显式选择，关闭 Inductor Graph | 现有固定形状 forward/backward 路径 | 现有固定形状 forward/backward 路径，关闭 Inductor Graph | 显式拒绝 |
| SFT / `chat_sft` | 可显式选择 | 训练 forward，禁用 Inductor Graph | 显式拒绝 | 显式拒绝 | 单 CUDA rank 且满足既有并行、监控约束时可请求 |
| CPT、Context Extension、Cold Start、Distill、RLVR、Joint、DPO / `stage_train` | 可显式选择 | 训练 forward，禁用 Inductor Graph | 显式拒绝 | 显式拒绝 | 单 CUDA rank 且满足既有约束时可请求 |
| 兼容 `chat_rl`、`post_train` | 可显式选择 | 训练 forward | 显式拒绝 | 显式拒绝 | 单 CUDA rank 且满足既有约束时可请求 |

`--execution-mode=auto` 使用原阶段判定。保留各入口旧 `--cuda-graph` 的语义。模式与旧
Graph 标志同时指定会报错。正式计划可以在阶段参数中声明 `--execution-mode`，未声明
时保留历史计划的默认输出。`scripts.launch_text` 提供跨阶段 `auto`、`eager` 和 `compile`。
Inductor Graph 的日志仅表示已请求，不作为捕获或 replay 成功的证据。

SFT、旧 RL、native stage 和兼容 post-train 写入版本化的 resolved forward 模式。恢复
沿用保存的执行请求，拒绝冲突的显式覆盖及已记录 resolved 模式的变化。历史记录有旧 Graph
选项时沿用旧选项，现有 checkpoint 原文、优化器状态和停用字段的兼容校验继续保留。

本批没有改动模型结构、训练目标、Muon 数学、FP8 资格或训练预算。九阶段 GPU 长训、
SM80/NCCL 资格、native 批处理、显存模型及新增性能收益仍需各自验收。

## RTX 3090 冒烟

在现有云端环境用本地源码改动运行一次定向测试，**54 通过，退出码 0**。
测试覆盖执行模式与正式计划、checkpoint 执行兼容、CUDA Graph、预取与数据顺序。
云端日志为 `/hy-tmp/nine-stage-smoke-3090/smoke.log`。

```bash
python -m pytest -q -r a tests/test_training_execution_modes.py \
  tests/test_checkpoint_execution.py tests/test_graph_single.py \
  tests/test_stage_prefetch.py tests/test_formal_plan.py
```
