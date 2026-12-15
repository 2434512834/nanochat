# BUG 审计补充（2026-12-14）

审计对象：`D:\Python\nanochat`，基线 HEAD `29926fc`。本轮审查模型与 KV cache、推理和聊天入口、Base/SFT/RL 训练与恢复、数据加载与 Token 缓存、评估及 campaign。Python 验证均在 WSL Ubuntu 的项目 `.venv` 中进行。以下问题定位与复现描述对应修复前的基线，用户授权后的修复记录见文末。已有的未跟踪日志和输出保留。

## 主要发现

### 1. [P2] 最后一步中断后，恢复无法补做最终评估

位置：`scripts/base_train.py:1310–1311`，关联第 1117、1295、1380、1536、1942 行。

训练最后一次更新完成后收到 SIGTERM，会跳过最终验证、CORE 和采样，保存 `signal_stopped` 检查点。恢复却把任何恢复起点都视为 `already_evaluated`；同时 `step == last_checkpoint_saved_step` 阻止同一步重新保存和发布 final 标签。循环随即退出，结束事件与 summary 又报告 `complete`。

WSL CPU 真实入口复现：设置 `num_iterations=1, eval_every=1`，在 update 1 后发 SIGTERM，再从 step 1 恢复。两次进程均退出 0；恢复没有 `Validation bpb`，检查点保留 `final_evaluation_complete=False` 和 `signal_stopped`，`labels.json` 没有 `final`，恢复事件却为 `complete`。

建议：持久化并检查各项评估是否完成；恢复最终步时补齐未完成工作，支持发布同一步的评估结果、最终状态和标签。不能仅以 `resuming` 推断评估已经执行。

### 2. [P2] HumanEval 把提前正常退出、没有执行测试的代码判为正确

位置：`tasks/humaneval.py:95–97`，关联 `nanochat/execution.py:122`。

评分只检查子进程返回码是否为 0，没有确认 `check(entry_point)` 实际执行完毕。生成内容若为 `raise SystemExit(0)`，会在定义测试和调用 check 之前退出，却获得正确分数，从而污染 HumanEval 和派生汇总指标。

WSL 最小复现：为加法题构造 `check(candidate): assert candidate(2, 3) == 5`，调用 `HumanEval.evaluate`。正确加法实现返回 True，错误实现返回 False，完全没有定义函数的 `raise SystemExit(0)` 也返回 True。

建议：在受控执行入口确认测试完整运行，并把提前退出视为失败；不要仅凭进程返回码决定题目通过。

### 3. [P2] 离线恢复预检使用默认参数，误拒绝有效检查点

位置：`scripts/base_train.py:284–296`，关联第 368、468 行。

离线预检发生在继承检查点的 `user_config` 之前。因此它看不到已保存的 `dataset_path`，并按命令行默认的 `core_metric_every=2000` 要求 CORE 资源，即使保存的配置已禁用 CORE。

WSL 真实入口复现：有效检查点保存了可用数据路径及 `core_metric_every=-1`；设置 `NANOCHAT_OFFLINE=1`，仅指定模型标签、恢复步和 CPU 设备进行恢复。进程退出 2，误报 dataset 未指定及 CORE eval_bundle 缺失。

建议：先读取检查点并合并恢复配置，再按实际生效配置执行离线资源预检。

### 4. [P2] CORE 的样本数限制同时截断 few-shot 候选池

位置：`scripts/base_eval.py:172–175`，关联 `nanochat/core_eval.py:191`。

`data[:max_per_task]` 同时成为待评分集合及 few-shot 候选池。设置 `max_per_task <= num_fewshot` 时，排除当前题后没有足够候选，即使原始数据充足，整个 CORE 评估也会报错。其他正数限制也会改变示例抽样上下文，无法仅将其解释为减少评分例数。

WSL CPU 复现：10 条合法选择题，2-shot，`max_per_task=1`，调用 `evaluate_core()`。抛出 `ValueError: CORE scoring failed: example 0: ValueError: Sample larger than population or is negative`。

建议：保留完整 few-shot 候选池，只限制待评分索引。

### 5. [P2] 推理基准的合法短提示长度会触发断言

位置：`scripts/infer_bench.py:207–209`，关联第 230、258 行。

`num_tokens // 10` 在 2–9 时为 0，导致提示为空、编码后仅有 BOS，随后断言失败。参数校验允许这些正整数；上下文余量自动裁到该区间时也会触发。

WSL 使用真实 RustBPETokenizer 的复现结果：`build_prompt(tokenizer, 1)` 和 `10` 成功；`2` 和 `9` 均抛出 `AssertionError: prompt text too short, increase the repetition`。

建议：至少构造一段提示，并按实际编码长度补足，再截到请求长度。

## 低频边界与统计问题

### 6. [P2，低频] 预检接受的极端温度会产生 NaN 概率

位置：`nanochat/engine.py:142–144`。

`GenerationConfig` 接受有限非负 Python 浮点温度，但采样 logits 固定转为 FP32。`1e-46` 下溢为 0，中心化后的最大 logit 产生 `0/0`；`1e100` 上溢，带有 `-inf` 掩码的候选产生 NaN。

WSL CPU 复现：对 `torch.tensor([[2., 1., -torch.inf]])` 调用 `sample_next_token`，上述两个温度及 `top_k=0` 均在 multinomial 抛出概率包含 inf/NaN 的 RuntimeError。

建议：稳定处理温度缩放，或在修改 KV 状态前明确拒绝无法支持的数值范围。

### 7. [P3] 滑动窗口的推理性能公式少算当前 Token

位置：`nanochat/gpt.py:434`、`:446–447`、`:467`。实际窗口语义可见 `nanochat/flash_attention.py:487–488`、`:550–552`。

左窗口 `left` 表示历史位置数，因此包含当前位置时最多读取 `left+1` 个 key；估算公式却使用 `left`。例如 `short_window=1` 的层在 decode 时读 2 个 KV，估算只计 1 个；8 Token 的 prefill 有 15 个可见 query-key 对，公式只计 8 个。默认大窗口误差较小，小窗口配置的 FLOPs、KV 读取量和利用率估算偏差明显。此项不改变模型 logits。

建议：统一窗口语义，并以实际可见 key 数计算推理统计。

## 审计时验证记录

WSL Ubuntu，Python 3.10.20、pytest 8.4.2，执行：

```bash
cd /mnt/d/Python/nanochat
PYTHONPATH="$PWD/data:$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -m pytest tests data/tests data/data_auditor/tests \
  -m "not slow" -q --disable-warnings --maxfail=10
```

结果：**878 passed、21 skipped、0 failed**，耗时 566.08 秒。数据审计子项目需要上述 `PYTHONPATH` 才能按其顶层包名收集测试。现有测试通过，不能覆盖或否定本报告单独复现的缺陷。

`git diff --check` 通过。审计阶段仅新增本报告，未修改产品源码。未执行长时间正式训练或多 GPU 端到端验证。

## 修复记录

1. Base 终点恢复识别未完成的终点工作，补做评估，并原子更新完成信息、恢复 best/final 标签。模型和 optimizer 文件、checkpoint ID、数据游标及原训练身份保持不变；中间步恢复继续沿用原有轨迹。新增终点离线恢复、完整终点幂等恢复、标签发布重试、元数据写入失败及身份/RNG 拒绝回归。
2. HumanEval 在候选代码的独立全局上下文之外生成每次唯一的完成标记，同时要求进程成功退出。覆盖顶层和函数内提前退出、`os._exit(0)`、普通输出及候选覆盖 `print`；通用 `execute_code` 退出语义不变。
3. Base 离线恢复在继承检查点数据路径和评估配置后进行依赖预检，集成测试只用模型标签和恢复步等最小参数完成离线恢复。
4. CORE 保留完整 few-shot 池，使用独立的 `max_examples` 限制评分数量；分布式同时检查完整数据量与评分量一致。覆盖单题 2-shot、评分前缀上下文一致性和多 rank 分派。
5. 推理基准先构造至少一段文本，再按实际编码结果扩充至目标长度。覆盖 1–10 Token、常规长度和压缩率较高的 tokenizer。
6. 正常温度保留原 FP32 运算及随机数调用；极端温度使用 FP64 和设备温度张量，避免 CUDA 将标量除法优化为倒数后溢出。覆盖 CPU/CUDA 上从 `5e-324` 到 `1e308` 的温度、掩码及平局概率；MPS 极端分支使用 CPU FP64 后回传概率。
7. FLOPs 和 KV 读取估算统一按 `left+1` 计算可见 key；完整注意力的训练估算约定保持不变。回归按实际因果窗口计数校验小窗口及单 Token 边界。

修复后验证结果：

- WSL 完整非 slow 套件在固定源码快照中执行：**972 passed、21 skipped、0 failed**，耗时 741.13 秒。测试范围仍为 `tests data/tests data/data_auditor/tests`。固定快照避免其他任务并发编辑造成模块缓存与源码不一致。
- 快照建立后，工作树另有检查点标签协议迁移及保留策略的并发补充。对最新合并内容重新执行训练恢复、检查点与离线预检：**60 passed、0 failed**，耗时 179.51 秒；这些改动与本轮修复兼容，已保留。
- 推理定向回归 **178 passed**，包含 RTX 4060 Ti 上的普通及极端温度测试；另外检查了 FP32 最大值、最小正常值及其两侧的 CUDA 采样边界，概率有限、归一化，掩码与平局行为正确。
- `python -m compileall -q nanochat scripts tasks data` 与 `git diff --check` 通过。未执行多 GPU 端到端或长时间正式训练。
