# 中文课程、数据隔离和三模型对测

## 改动前记录

本轮只开发。验收状态 **BLOCKED**，未执行训练、测试、验证或对测。

基线为本地 `main@3f2d0953706270667cc6b3a6ad47c6bb46988f07`，本地跟踪引用 `origin/main` 相同。与任务引用的 `cd653c84` 比较，已增加课程生成器、训练运维和质量审计等代码。原工作区的 `eval/loss_eval.py`、`nanochat/corpus/registry.py`、`scripts/agent_smoke.py`、`scripts/chat_sft.py`、`scripts/training_cli.py` 有修改。另有未跟踪的 specialists、训练运维模块、审阅和实验文件、备份及输出，均须保留。按消息中 01–03 的要求开发，未见单独任务附件。项目指定 WSL Linux，仓库声明 Python 3.10+、torch 2.9.1、tiktoken 0.11.0、pyarrow 21+。实际安装版本与硬件未探测。

|目标与已确认现状|实际调用链和计划改动|风险与待验|
|---|---|---|
|01 补齐中文能力入口。提交 `24a90db` 已包含三个模块，部分题目的条件、输出指令和留出标签需要对齐|scripts.zh_curriculum → data.zh_skills.publish → curriculum → zh_reason → 训练视图与中文评分。预计改 zh_reason、publish 并新增 test_zh_reason|新题与旧数据的 SHA、历史指标可比性。待验分区、语义复算、证据引用、确定性与已冻结版本读取|
|02 隔离会话和训练阶段。旧 NFC 正文摘要保留空白和宽度，不能覆盖历史报告的紧凑匹配。Parquet 视图和后训练的分区检查分开进行，部分会话字段未进入实际准入|data.cli / scripts.d32_lccc → data.parquet.convert_to_parquet → 数据视图。scripts.launch_text → scripts.training_cycle → training_routes.pipeline_audit / admission。scripts.training_quality → training_ops.quality、quality_index、quality_rules。共用 data.session_identity，新增 LCCC、质量和全链路测试|高风险为跨集误放行、过度折叠、截尾、代表选择、索引膨胀、旧摘要复用与续训漂移。待验跨格式、跨阶段、反序输入、重复、损坏、变更、重放与原子发布|
|03 统一三方判分。旧协议无法逐条核对外部模型的终止条件|experiments/text_lab/benchmark/bench.py 生成题集 → scripts.paired_eval 采集 → bench 校验与配对评分，新增业务题生成和 test_paired_benchmark|终止与长度边界、参考答案外泄、错配、漏答和版本混用。待验旧版兼容、新版异常分母、采集、冻结题集与真实三方结果|

计划在后续 WSL 验收中先执行定向及历史回归，再对全量数据重建新版本、逐阶段复扫并核对 SHA256。保持模型、优化器、分词器、训练默认值与已发布数据不变。同一冻结输入需对照连续训练和中断续训的损失、梯度、有效更新、优化器状态、数据游标及 RNG。后续再测真实 GPU、分布式一致性和同机同输入的耗时、内存及吞吐。历史报告中的比例仅是旧快照的风险线索。
