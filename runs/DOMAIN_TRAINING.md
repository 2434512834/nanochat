# 专项训练与验证

从 WSL Linux 项目根目录运行。仓库内 data/repair 已按 32 组生成样例。以下生成命令要求新的目录。

```bash
.venv/bin/python -m scripts.reasoning_curriculum data/new-pilot --groups 64
```

每组包含算术链、力学、排序约束、证据问答各一条。训练与验证另有跨文件修复任务。训练、验证、开发、校准、测试使用不同的任务编号。它们共享题型模板，适用于流程验证，不能代表跨题型泛化能力。

## 运行

先将配置中的 source 改成实际检查点，确认上下文能容纳完整轨迹。示例检查点为 checkpoints/cold 第 100 步。

```bash
.venv/bin/python -m scripts.self_improve runs/domain_repair.json
.venv/bin/python -m scripts.stage_pipeline runs/project_agent.json
.venv/bin/python -m scripts.reasoning_search --source-dir checkpoints/cold --source-step 100 --dev data/repair/dev.jsonl --calibration data/repair/calibration.jsonl --consensus 3
```

- retry_failed 只在训练集对所有候选均未通过的任务增加一次纠错搜索。重试单独消耗一份搜索预算，提示不包含参考答案。无合格修复时停止。
- consensus 对非探索、非算术求解采用一致票提前退出。agreement 是一致票比例。评测只统计至少两次尝试的样本，报告 Brier 分数和 10 桶 ECE。adjusted 使用独立校准集的平滑分桶正确率，空桶保留原分数。校准不改变最终回答。
- calculation 逐步重算有理数并检查最终单位，分数用最简字符串表示。evidence 核对答案和完整引用编号集合，无法支持时应输出空答案和空引用。数据作者需先保证依据与标签真实一致。
- 工程环境用虚拟文件系统和隔离 Python 函数串联。模型能查看公开测试结果。修改后须重新测试通过再提交，隐藏检查覆盖单文件和跨文件行为。未开放任意仓库命令、依赖安装或联网。

## 长上下文

runs/context_million.json 在 128K 后增加 256K、512K、1M 阶段。需要自行准备配置所列的长文档和短序列回放语料。使用 scripts.stage_pipeline 启动。最终评测考查头、中、尾检索和跨段实验记录校正，同时复查历史长度。只有实际模型通过评测才可认定达到对应长度。
