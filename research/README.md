# NanoChat 中文 Dense 持续研究

按原表顺序保留 196 个独立项目页。优先看 [进度](PROGRESS.md)、[项目目录](PROJECT_CATALOG.md)、[技术处置](PROJECT_COMPARISON.md) 和 [训练说明](ARCHITECTURE.md)。

## 从证据到决策

- [本轮基线](MASTER_PLAN.md) 与 [源码复核](CORE_REVIEW.md) 记录原始调用关系、首组项目及风险。身份错误、版本复用、权重和训练入口的边界分别见 [检索和小模型](REPRESENTATION_REVIEW.md)、[算法](ALGORITHM_REVIEW.md)、[型号复核](MODEL_RELEASES.md)。
- [技术优先级](TECHNIQUE_DATABASE.md)、[修改和回滚](OPTIMIZATION_LOG.md)、[统一训练基准](../实验报告/研究对照/BENCHMARK_RESULTS.md)、[分词](../实验报告/研究对照/TOKENIZER_EXPERIMENT.md)、[数据](../实验报告/研究对照/DATA_EXPERIMENT.md) 与 [回归](../实验报告/研究对照/REGRESSION_RESULTS.md) 记录实验。[决策](DECISIONS.md) 说明尚未获准的项目。
- [catalog.json](catalog.json) 存放工作簿原值、单元格链接、行号和文件 SHA-256。工作簿仅用作输入，存在错行链接、厂商错误和多次重复的模型系列，不能按 URL 或项目名去重。
- [sources.json](sources.json) 是本轮检索快照。189 条有可访问的候选仓库或相关仓库，涉及 155 个不同地址，187 条有默认分支提交日期。其余按模型卡、作者、框架等证据分开处理。355 个文件指纹涵盖 165 份 Markdown、180 份 Python、1 份 CUDA、4 个 Shell 与 5 个 YAML。按路径计数，未把相关框架等同于原始训练代码。默认分支可能移动，以文件 blob SHA 为准。papers 为文档中提到的论文线索，不表示已审读全部论文。
- own 表示所读仓库内的文件，linked 是关联实现。页面的首个符号由静态提取产生，变量、导入或配置均可能命中，只供进一步追踪。未核实项保持待核。上游文档与代码只读，不执行。评测数值只来自本地。
- 任务清单见 [PROGRESS.md](PROGRESS.md)。初筛、复核、深审是不同证据等级。一条记录只有完成身份、维护、原始或替代入口、算法与全部训练维度、本地差异、限制和验收证据后才能标深审。不开源或暂不可访问时写明证据和阻塞原因，不要复制邻近型号的结论。

## 接续方法

在 WSL 项目根目录运行。表格脚本再次读取同一文件会核对 SHA 和全部行列，发现不同拒绝覆盖。更换来源时另存再逐行核对。

```bash
python -m scripts.research_catalog "/mnt/c/Users/24345/Desktop/模型优化0525/01_模型竞品/全球热门文字LLM训练项目清单_仅保留SHEET1_合并版.xlsx"
python -m scripts.research_progress --check
```

每次先看 AGENTS.md 与 docs/regression-audit-policy.md，核验本地文件基线。按队列打开 projects/NNN.md，原始页和引用不删除，追加新的核查日期、固定版本、证据、差异和实验结果。修改第二段的阶段与处置标记。深审和阻塞均需要“验收证据”二级标题及真实内容。每项运行 `python -m scripts.research_progress` 原子更新三个索引，随后带 --check 复核。索引工具不会重写项目页。

本机已安排每两小时接续一次。调度依赖本地 Codex 及设备可用性。设备离线时以这些文件为恢复点。等所有项目有结论、适用的高价值方案已完成或有具体阻塞后暂停。
