# 独立离线训练报告

状态为 IMPLEMENTED，实际运行 NOT VERIFIED。本轮未执行命令。

## 使用

在 WSL 项目环境中，选择一个已有训练运行目录和一个全新的报告目录。

```bash
python -m scripts.training_ops report outputs/text-a800-p1 outputs/report-a800-v1
python -m pytest -q tests/test_training_report_ops.py
```

`nanochat.training_ops.report.build_report(root, output, comparison=None)` 可在训练结束后单独调用。传入的 comparison 必须是已有历史实验比较结果字典，报告不重算实验胜负。输出目录包含以下文件。

| 文件 | 内容 |
|---|---|
| report.html | 可直接本地打开的中文报告。SVG、样式、数据均嵌入，无脚本或 CDN |
| report.json | 各节、曲线预览、源文件相对路径、字节 SHA256、告警和缺失章节 |
| report.csv | 曲线使用的完整观测值，列为 source、step_or_stage、metric、value |
| report.md | 可在终端或 Markdown 查看器读取的章节记录 |
| manifest.json | 各产物 SHA256 |
| summary、configuration、quality、mixture、health、memory、performance | 对应的独立 JSON 章节 |
| evaluation、promotion、errors、checkpoints、comparison、final | 对应的独立 JSON 章节 |

## 统计口径

每个 RunRecorder 启动目录单独核对 manifest 和 events 中的运行 ID、启动 ID、阶段、事件序号，以及 update 步骤的单调性。汇总只累计该次启动的 update 事件。跨启动计数可能包含回滚或重做，不能再相加推断成功更新总量。检查点中保存的监督比例、实际曝光和重复率按各自累计快照显示。声明文件大小仅来自 checkpoint_manifest，模型权重与优化器分片完整性仍需专门检查。

计划与预检来自 plan.json 和 preflight.json。若同目录保存了冻结的 recipe.json、sft_recipe.json、质量报告或训练预算，也会出现在相应章节。阶段和能力评测读取 decision、eval、capabilities、context、sft_eval 及 promoted 等已有结果。记录中指向其他目录的路径不自动追踪，不加载模型、数据集或封存题目。

在有相应证据时，图中包含训练 Loss、验证 BPB 和 CE、学习率、梯度范数、激活 RMS 及逐层热力图、采样参数更新比例、显存、GPU 利用率、输入及有效吞吐、读取耗时、任务和领域指标、阶段回退、Token 分布、重复率、监督比例与预算使用率。时长和 Token 计数存在缺测时不补零。吞吐采用所记录的 Token 数除以 update 耗时。训练验证差距只展示监控模块已经按协议记录的 validation_gap，不从不同阶段的值推算。能力矩阵按协议指纹分曲线。未采集 GPU 实际利用率时不以理论 MFU 替代。

## 边界与风险

报告记录读取时已完整换行的日志前缀，并绑定前缀 SHA256、读取字节数和打开时文件长度。缺少结束事件或读取到尚未写完的末行会标记 PARTIAL。输入不是跨所有文件同时冻结的快照。需要归档时应在训练写入结束后使用全新目录重新生成。格式损坏、重复 JSON 键、非有限数值、事件错序或身份冲突将阻止发布。标记为 fixture 的结果不纳入正式报告。

Web 内容转义，配置中的常见密钥字段会脱敏。路径、运行参数和异常消息可能含本机信息，报告仅供本地使用。未采集的章节显示无记录，报告状态不代表模型通过验收。

基线为 `main@cd653c8`，工作区含其他并行开发。本次新建独立 report.py 和测试，不改写事件、检查点或训练入口。调用链为 CLI → build_report → 读取已有证据 → 同目录暂存 → 原子发布。主要历史风险为不完整日志被当成完整运行、重复累计、数据口径错配、并发发布及大文件额外内存。已准备截断、损坏、重试、测试夹具、转义和曲线抽样测试，均未执行。大规模运行的体积、耗时和长期并发读取仍待验证。
