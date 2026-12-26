# 第一批开发记录（11–13）

## 修改前基线与计划

本地 `main`、本地跟踪引用 `origin/main` 和任务指定提交均为
`3f2d0953706270667cc6b3a6ad47c6bb46988f07`。工作区另有未提交的中文课程、
Agent、语料、训练和评测改动，以及未跟踪的专项发布器、试验、备份和输出。
它们属于开发基线。按消息中的任务说明开发，未找到单独的
`nanochat_Codex_tasks_11-25.md`。已阅读仓库规范和相关审计资料。仓库约定
WSL Linux，声明 Python ≥3.10、torch 2.9.1、tiktoken 0.11.0、pyarrow ≥21。
本机 WSL 列表未给出发行版信息，实际依赖、CUDA 和硬件版本没有采样。

|目标和已确认的代码现状|计划文件和调用链|风险和拟验收项|
|---|---|---|
|11 防止错引和漏检导致提前结束。原公开检查只匹配引文中的数字，部分题型只检查格式，搜索把无诊断视为通过。错误发生率未知。|scripts.zh_matrix / zh_eval → eval.zh_generation.evaluate_episode → _search → nanochat.reasoning.scaling.search → 新 zh_verification、zh_steps → Engine 生成与修订 → eval.zh_scoring。scripts.reasoning_search 复用同一策略。计划改这些入口、增加 runs 配置、定向测试和中文文档。|P0 为错误通过、参考泄漏，P1 为错误拒绝和历史指标不可比。计划覆盖甲乙错引、同数字异人、时间和字段、冲突、猜测、错前提、步骤、空和非法 JSON、预算耗尽及终止标记。|
|12 复用既有 math、logic、text 专项。现有生成和按行混排不能直接表达按子题配额的分级训练。|scripts.zh_specialists → data.zh_skills.specialists / publish → 冻结的分组课程与 SFT、RLVR 视图 → nanochat.local_recipe → scripts.chat_sft。计划新增专题配置、课程模块、测试和文档。|P0 为错误监督和跨集污染，P1 为配额或恢复漂移。计划覆盖题型复算、整组隔离、留出集、摘要变更、回放、完整监督边界。|
|13 现有 prepare_downloads 只索引待审行，不能直接用候选数表示训练量。|scripts.convert_candidates → data.review_candidates → 原始行与索引 → 严格解析、分流、审核和完整渲染 → local_recipe → chat_sft。计划增加独立配置、测试和文档。|P0 为错位、误放行和工具观察进入监督，P1 为截断、泄漏、重复和指纹漂移。计划覆盖源变动、异常记录、审阅决定、身份、掩码、故障发布和重放。|

不修改模型、词表、特殊 Token、优化器、检查点或默认训练入口。各项由独立
入口或配置启用。后续验收计划在 WSL 运行定向和历史回归以及真实 CLI，比较
固定数据连续训练与中断恢复的监督权重、数值、梯度、参数更新、优化器、游标和
RNG。还需在 4060 Ti 16GB、A800 单卡与适用的多 Rank 环境测量训练、推理、
吞吐、显存和耗时。本轮按要求暂缓全部验证。

## 开发结果

|项|实现和入口|状态与边界|
|---|---|---|
|11|[公开证据验证器](../数据与中文能力/zh_eval.md#公开证据验证器) 和 [对照配置](../../runs/zh_verification.json)。`zh_format` 共享格式协议，`zh_verification.public_check`、`zh_steps.check_steps`、`scaling.search` 和 `zh_scoring.summarize` 分开处理核对、候选选择和事后统计。|已写代码，未运行。P0 错引和仅格式通过的风险由显式判定、精确引用与拒绝路径处理。仅支持文档列出的封闭题型。历史 verified 指标不可直接混用。|
|12|[专项课程](../数据与中文能力/zh_specialist_course.md) 和 [课程配置](../../runs/zh_specialist_course.json)。复用现有 `scripts.zh_curriculum` 的 data、near、freeze，扩展 `specialists` 的生成、分组、`course.plan` 与 `publish.training_rows`。|已写代码，未运行。示例包括 26 项数学、17 项逻辑、35 个文本选项。P0 错误监督与分区泄漏需通过复算、掩码和真实数据审计验收。|
|13|[候选转换器](../审计/review_candidates.md) 和 [转换配置](../../runs/review_candidates.json)。`data.review_candidates.convert` 适配推理与工具，`scripts.convert_candidates` 提供 scan、export、freeze。|已写代码，未运行。P0 错位、误放行和观察误监督由重联、审批、分区保护和原有渲染器处理。工具不执行，候选语义待审。下载报告中的 358,655 行尚未转换，实际可用数未知。|

上述 P0 项是需防范的风险，实际发生率未知。新增测试包括
[引用](../../tests/test_zh_verification.py)、[步骤](../../tests/test_zh_steps.py)、
[搜索和评分](../../tests/test_zh_eval.py)、[专项课](../../tests/test_zh_specialist_course.py)
和[转换、导出及重放](../../tests/test_review_candidates.py)。未修改历史数据和断点。

## 历史风险和验收记录

|规范项目|关联和后续检查|结果|
|---|---|---|
|4.1 CUDA 与流|沿用现有 Engine 和训练实现，未改流、缓冲区或生命周期|间接相关，未实测|
|4.2 数值|整数、非有限 JSON、置信度、课程配额及梯度溢出|未验证|
|4.3 训练|完整助手轮、观察遮罩、零监督、参数更新和 RLVR 投影|未验证|
|4.4 采样|修订预算、上下文、截断、错误及不确定候选|未验证|
|4.5 KV 与注意力|未改后端或缓存读写，需在真实推理入口检查多次调用|间接相关，未实测|
|4.6 恢复|SHA256、原子发布、源变动和冻结配方重放|未验证|
|4.7 数据与分词器|保留 13000 词表与原特殊 ID，待验原始行、分区、近重复和编码|未验证|
|4.8 分布式|未改通信及优化器，需核对训练分发与各 Rank 恢复一致性|间接相关，未实测|
|4.9 性能|额外生成次数、验证器开销、转换内存、磁盘与训练吞吐|未验证|

按用户最后指示仅完成开发和静态检查。实际使用 Git 读取基线，对本批已跟踪
文件执行 `git diff --check`，退出码为 0，Git 有 LF 转 CRLF 的工作区提示。
在 PowerShell 对本批 27 个路径作严格 UTF-8 读取、冲突标志、空字符和行尾空白
扫描，未发现对应异常。三个 JSON 配置均可由 `ConvertFrom-Json` 读取。
人工阅读调用链和字段契约。没有运行 Python 编译器、项目程序或数据扫描。

测试执行 0 项，通过、失败、跳过无运行报告。未启动训练、推理评测或 GPU。
Loss、梯度与范数、参数变化、优化器状态、RNG 和精确恢复均未验证。
没有新旧吞吐、显存、运行时间或变化百分比。正式验收状态为 **BLOCKED**，
关键运行验收按要求暂缓。此记录不代表模型能力达标。
