# MID 训练与预算

## 修改前记录

2026-12-25，main 与 origin/main 同为 ce3656fa8eedbbd4c56006c91279eadbd35d64ea。
主任务已保存工作区、环境及 Linux 单卡基线。已有 DSA、优化器、索引器、测试、审计和未跟踪实验产物，
并有同期 BASE、SFT 及评测改动。保留这些文件，不对历史检查点做迁移。
单卡基线 80 项通过、2 项跳过，原覆盖率示例 dry-run 退出 0。这些是修改前证据。

数据由 prepare_formal_data.mid_rows 去重后进入各域 JSONL。
formal_plan.compile_recipe 和 launch_text.build_plan 生成 V2 计划，
mid_train.apply_budget 与 compile_plan 将七个阶段编译为 CPT 命令。
training_cycle.run_cycle 经 stage_pipeline 和 stage_train 调用公平采样、窗口索引、
优化器、Exposure 和 supervision_report，保存检查点后执行验证与晋升门禁。
独立 MID 入口也调用 compile_plan。旧分组循环已含最后一组，先补边界测试。
待处理风险包括主源被回放补足、重复率失控、长 BASE 被误扩容及不可整除批量。

## 回归计划

九类风险按规范逐项核对。异步执行与流、数值与梯度、KV 缓存不改实现，保留现有单卡回归。
训练与优化器核对监督下限和真实更新，采样与上下文核对 2K 和原生 12K。
检查点核对预算身份与失败停止，数据与分词核对 0 至 512 条的完整 64 条分组。
分布式只保留按进程数整除与统一计数路径，本轮不执行。
性能与代码质量核对新增汇总只使用既有计数，不声称吞吐提升。
验证包括七阶段 dry-run、覆盖不足、重复超限、配置冲突、定向单卡和原训练链回归。

## 七段真实口径

`knowledge → math → code → logic → instructions → long → fusion` 保持原顺序。
`prepare_formal_data.mid_rows` 已使用含末端的完整 64 条窗口。三个主题去重后，
知识集保留每条有效文本，长文集只保留完整组，余数不填充、不重复。原函数保持不变。
`tests/test_frontier_mid_sft.py` 检查 0、1、63、64、65、127、128、129、192、256、512 条输入，
核对计数、内容顺序、重复和尾部。既有 `test_facts_review.py` 的跨主题断点回归保留。

| 约束 | 计划与训练期校验 |
|---|---|
| `target` | 所有训练源实际有效监督 Token 的下限。`targets_per_window` 必须来自抽样测量 |
| `train_target` | 主源最低有效监督量，不能由 replay 或其他任务补足 |
| `global_windows` | 每个更新的全局窗口数，须整除进程数，商等于单进程梯度累积 |
| `min_train_coverage` | 主源被提交过的物理 JSONL 行数除以主源总行数。须有公平采样和稳定索引 |
| `max_train_repeat_ratio` | 可选上限。主源重复抽取次数除以主源全部抽取次数，值域 [0,1]，依赖覆盖门禁 |
| `successful_updates` | 来自训练提交的更新号，另记录实际全局窗口、累积步数和有效监督均量 |

同一长文的不同窗口第二次出现按重复文档计数，逐窗口重复值在 `repeated_windows` 中另报。
文档是本阶段输入行。长文组中的 64 个原始对话不能当成 64 次覆盖。零抽取时重复率记 0，
主源暴露下限和覆盖率仍会阻止误通过。执行前用 `ceil(target / (targets_per_window × global_windows))`
估算更新数。`input_tokens_per_update_ceiling` 是窗口数与长度的乘积，
只代表上限。更新数不等于已满足监督预算。最终更新前的检查点可保留进度，
终点任一门槛未达立即报错，拒绝发布该候选，不追加更新、不放宽阈值。

`runs/mid_budget.example.json` 仅展示总量，不能作为 D32 新正式计划的完整准入证据。
`runs/mid_coverage.example.json` 提供七段主源及覆盖预算，可在独立副本上为每段加
`max_train_repeat_ratio`。下例仅说明字段，阈值不代表实测推荐。

```json
{"target":1048576,"targets_per_window":128,"global_windows":32,"train_target":262144,"min_train_coverage":0.5,"max_train_repeat_ratio":0.25}
```

## 上下文与批量

BASE 2048 时，长文阶段仍按原流程扩展到 4096。
原生 BASE 为 4096 或更长时，MID 使用 4096 的训练窗口，继承原模型容量，
不应用反向扩展。`--require-full-length` 保留训练、验证数据的整窗检查和实际整窗更新门禁。
无扩展声明且窗口超过容量时拒绝。独立 MID 的执行模式从指定父检查点读取容量，
仅编译不读权重时不能由输出推断实际扩展成功。

单卡微批 1 下，262144 不能整除 12288。启动器直接拒绝，不暗中改变批量。
`runs/base_equal_context.example.json` 是独立短程 BASE 预算，四种窗口均为每步 245760，
共 3 步、737280 个输入位置。2K、4K、8K、12K 的梯度累积依次为 120、60、30、20。
这不等于正式输入总量，也不证明四档显存都能支持完整更新。该文件只约束 BASE。

## 启动、恢复与回滚

```bash
python -m scripts.launch_text a800 --dry-run --no-teacher --mid-budget runs/mid_coverage.example.json
python -m scripts.launch_text a800 --dry-run --no-teacher --base-context 12288 \
  --stage-budgets runs/base_equal_context.example.json --mid-budget runs/mid_coverage.example.json
python -m scripts.formal_plan --mid-budget "$MID_BUDGET" --output "$NEW_PLAN"
python -m scripts.mid_train "$MID_SPEC"
```

`MID_BUDGET` 为已核验七段预算。`NEW_PLAN` 须为新文件。`MID_SPEC` 是已含 `source.dir`、`source.step`、
独立 `run_dir` 及整套 `supervision_budget` 的 MID 配置，不能直接传入单独的预算文件。
经授权后，启动和恢复均可执行 `python -m scripts.mid_train "$MID_SPEC" --execute`。
`stage_pipeline` 逐阶段检查已有终点或最近可续训步，复核父代及计划身份。
失败时保留 `promoted.json` 指向的上次批准检查点。要回滚并开新分支，
先按 [生命周期](09_PRETRAINING.md) 执行 `inspect_parent`，再用另一个
`python -m scripts.stage_pipeline "$ROLLBACK_MANIFEST"` 启动指向已批准父代的 V1 后续阶段。
不能用新的七段完整 MID 清单冒充旧计划的中途恢复。

## 证据与限制

**PASS WITH LIMITATIONS**。单进程 CPU 和单卡 CUDA 均执行
`tests/test_frontier_mid_sft.py::test_mid_real_update_and_repetition_gate`。模型容量 128，
训练窗口 64，主源一个物理文档，单次更新累积两个窗口，实际重复率 0.5。
上限 0.5 时确认参数改变、存在优化器状态、主源有效监督量大于零、训练窗口缩短而模型容量保持原值。
上限 0.49 时终点拒绝，并确认没有发布失败候选元数据。后者发生在更新之后，
不会撤回进程内已经计算过的更新，恢复时须用先前批准的检查点。

`python -m pytest -q tests/test_frontier_mid_sft.py` 为定向入口。
代码修改集中于 `scripts/mid_train.py`、`scripts/stage_train.py`、
`nanochat/training_routes/exposure.py` 和正式启动器。CLI 非默认参数会进入训练设置与恢复契约。
单卡短测和正式回归统计以 [本轮记录](../../实验报告/专项测试/23_REGRESSION_RESULTS.md) 为准。
包含 MID 的 CPU 归档组共 2 项通过、1 项跳过，用时 3.87 秒。
包含 MID 和 SFT 的 CUDA 组合共 3 项通过，用时 12.94 秒。这是测试组总耗时。
七段正式数据的实际测量预算、所有阶段的连续晋升、12K D32 整步及其续训、跨进程结果和吞吐变化均未验收。
