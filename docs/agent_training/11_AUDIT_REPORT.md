# 中文 Agent 训练开发交付与审计记录

**开发改动已写入工作区，验收状态 BLOCKED。** 用户明确将全部验证推迟。这里记录源码路径和拟验收项，所有通过条件仍待取得运行证据。

## 修改前基线与计划

- 当前分支 `main`，HEAD `cd653c842443d208b06b96d3e91307753fcd1327`，本地 `origin/main` 同提交。开始时已有多处未提交和未跟踪工作，包括中文数据、评测、检查点、`scripts/stage_train.py`、启动脚本、实验及输出目录。增量接入阶段训练器，其他正在进行的工作保留。未切换分支、清理或推送。
- 目标运行环境为 WSL Linux，项目声明 Python ≥3.10、torch 2.9.1、tiktoken 0.11.0、jsonschema ≥4.18。WSL 实装依赖、GPU 和 CUDA 版本未核实。依据仓库回归规范、历史调用链和训练资料及当前源码定位，历史报告不作本轮通过证据。
- 目标是把中文工具选择、多轮动作、证据、纠错和独立评测接到真实训练器。原有交互式 RLVR 已经调用模型和工具，原有 DPO 会屏蔽历史回复，规则与教师轨迹已有终态验证。已确认任务表依赖可见 token，旧终态检查主要关注答案、工具名和结果，无法表达全部执行约束。实际模型能力不足的原因尚未知。
- 影响链为离线场景与工具定义 → Session 与轨迹 → 编码、磁盘、采样、领域评测 → 模型生成与验证 → 策略或监督目标 → 梯度、优化器、检查点 → 模型推理和独立套题。详见[架构](01_ARCHITECTURE.md)。
- 修改前约定的后续验收包括协议边界和反例、切分与回放、真实 tokenizer 位移标签、微型 Dense 参数变化、连续 4 步和中断 2+2 步、原有入口回归、硬件实测与冻结留出集。新增风险包括身份串扰、未来观察泄漏、过度约束合法路径、伪更新、重试副作用、检查点与日志错位、性能开销。

## 模块交付

表中开发前状态仅描述已有源码。训练列说明接入路径，所有模块本轮均未实际训练。对离线运行的判断来自依赖设计。

| 模块 | 开发前 | 本次开发 | 文件或目录 | 测试结果 | 进入真实训练 | 离线 | 续训 | 需正式验证 | 当前限制 |
|---|---|---|---|---|---|---|---|---|---|
| 工具和权限 | PARTIAL | v2 协议、模拟状态、受控并行、回合更正 | nanochat/agent | 未执行 | 供 KD、RLVR 调用 | 是 | 按局重建 | 是 | 本地模拟，超时在返回时判定 |
| 行为奖励 | PARTIAL | 显式约束、真实证据、状态、权限与过程诊断 | behavior.py、session.py | 未执行 | RLVR 评分 | 是 | 按版本绑定 | 是 | 只覆盖声明的约束 |
| 中文数据 | PARTIAL | 可重放的四视图、反事实、分层留出和 SHA256 | data/agent_zh | 未执行 | 训练输入 | 是 | 按种子重建 | 是 | 合成语料，语义近重复需另审 |
| 环境身份 | BROKEN | 分离任务索引和可见 token | agent_examples.py、disk_examples.py、rollout | 未执行 | 采样、策略、验证 | 是 | 数据绑定 | 是 | 旧调用者裸 tuple 保留兼容键 |
| Agent SFT / KD | PARTIAL | 完整动作、错误轮屏蔽、规则与本地模型示范 | encoding.py、trajectories.py、distill.py | 未执行 | 原生监督交叉熵 | 是 | 更新边界 | 是 | 规则 KD 与 SFT 可能重复 |
| 动作偏好 | PARTIAL | 重建分叉并判定负例，复用末轮 DPO | views.py、encoding.py | 未执行 | 原生 DPO | 是 | 更新边界 | 是 | 单动作偏好 |
| 交互策略 | PARTIAL | 会话、真实采样、分组信号和更新记录 | policy.py、stage_train.py、agent_audit.py | 未执行 | 原生 RLVR | 是 | 更新边界 | 是 | 无奖励差异时阻止更新 |
| 课程 / 混合 | PARTIAL | 七级、dev 晋级、困难和基础回放、有效 token 配比 | agent_curriculum.py、runs | 未执行 | 采样器 | 是 | 状态随优化器保存 | 是 | 详细审计和课程限单设备 |
| 训练流水线 | PARTIAL | 预览、阶段选择、门槛与恢复 | agent_pipeline.py、pipeline.py | 未执行 | 调用原生训练进程 | 是 | 冻结计划 | 是 | 需本地检查点或 BASE 数据及词表 |
| 独立评测和推理 | PARTIAL | 模式隔离、反事实、普通中文前后评测 | agent_eval.py、agent_chat.py、evaluation.py | 未执行 | 只读模型 | 是 | 不适用 | 是 | 仅原生模型，约束限 JSON 语法 |
| 轻量报告 | MISSING | 限时离线测试与独立证据 | agent_smoke.py、tests | 未执行 | 测试代码含微型训练 | 是 | 含恢复用例 | 是 | 尚无任何报告或成绩 |

## 新增和修改文件

大括号内列出同一目录的不同文件。仅列本次工作，不包含基线已有改动。

**新增**

- `data/agent_zh/{__init__,generation,scenes,views,publish,distill}.py`
- `nanochat/agent/{protocol,runtime,simulation,behavior,inference,json_decoding,evaluation,pipeline}.py`
- `nanochat/training_routes/{agent_examples,agent_curriculum,agent_audit}.py`
- `scripts/{agent_data,agent_pipeline,agent_chat,agent_eval,agent_smoke}.py`
- `runs/{agent_tool_smoke,agent_tool_formal,agent_curriculum}.json`
- `tests/{test_agent_protocol_v2,test_agent_dataset,test_agent_training,test_agent_evaluation,test_agent_smoke_reporting}.py`
- `docs/agent_training/{README,01_ARCHITECTURE,02_TOOL_PROTOCOL,03_DATASET,04_SUPERVISION,07_RLVR,09_EVALUATION,10_FORMAL_RUN,11_AUDIT_REPORT,12_SMOKE}.md`

**修改**

- `nanochat/agent/{session,trajectories}.py`，按协议分派，保留纠错上下文。
- `nanochat/rollout/__init__.py`，`sample_group` 使用独立身份，接入可选奖励与生成记录。
- `nanochat/training_routes/{admission,disk_examples,encoding,joint,policy,sampling}.py`，涵盖 `SplitGuard.check`、磁盘往返、`encode_row`、领域与难度选择、`policy_update` 和去重。
- `scripts/{stage_train,kd_generate}.py`，接入训练、恢复与轨迹来源保护。
- `eval/stage_metrics.py`，验证阶段按实际任务身份统计命中。

## 问题与风险处置

| 编号 | 级别 | 原因与处理 | 待执行用例 |
|---|---|---|---|
| A1 | P0 | 可见提示键无法表示同题多环境。新增隐藏身份，随样本保持，拒绝同 ID 冲突 | test_agent_task_identity |
| A2 | P0 | 单看答案和已用工具集合会漏掉禁止行为、跳步与猜测。用 v2 显式步骤、参数绑定和权限检查 | test_agent_protocol_v2 |
| A3 | P1 | 纠错历史可能变成正向监督。渲染前分离标志，屏蔽错误轮和停止符 | test_agent_target_shift_and_split |
| A4 | P1 | 仅对轨迹成功率或非空损失计数无法说明模型在更新。新增策略信号、梯度与参数变化报告 | test_agent_controlled_policy_update、test_agent_free_generation |
| A5 | P1 | 反事实派生数据、旧 KD 导出或通用观察可能混淆身份。按场景切分，v2 蒸馏绑定来源，禁用 test 派生 | test_agent_dataset |
| A6 | P1 | 中断日志可能比已提交权重多出若干步。存档未提交尝试，按恢复边界继续 | test_agent_journal_restore_preserves_uncommitted_attempt、test_agent_real_sft_resume |

上述条目均为已编写的处置逻辑，尚未验证修复效果。

## 九类历史回归对照

| 类别 | 关联和计划 | 状态 |
|---|---|---|
| CUDA 与异步生命周期 | 预取和并发复用模型，后续检查跨流依赖、生命周期与显存 | 未验证 |
| 数值稳定性 | FP32/BF16、极值、非有限、全零梯度、KL 与优势 | 未验证 |
| 训练正确性 | 全窗口标签、移位、偏好对、无信号及真实参数更新 | 未验证 |
| 生成与边界 | 上下文、预算末端、特殊符、约束模式与自由模式 | 未验证 |
| KV 与注意力 | 未改内核或缓存算法，关联生成回归和后端一致性 | 未验证 |
| 检查点 | 源身份、优化器、调度、随机状态、数据顺序、奖励与故障恢复 | 未验证 |
| 数据与 tokenizer | 严格 JSON、中文、跨集合泄漏、摘要、重复与掩码 | 未验证 |
| 分布式与优化器 | 共用训练路径仍需多 Rank 回归，新增证据和课程仅限单设备 | 未验证 |
| 性能与质量 | 对比开关审计、并发及预取时吞吐、内存和峰值显存 | 未验证 |

## 命令索引与实际结果

- [生成、校验、教师与学生数据](03_DATASET.md)与[监督、KD、DPO](04_SUPERVISION.md)
- [策略更新、奖励与恢复](07_RLVR.md)及[配置参数、完整预览、正式命令](10_FORMAL_RUN.md)
- [推理、约束解码、冻结评测](09_EVALUATION.md)及[离线报告与用例](../../实验报告/专项测试/12_SMOKE.md)

本轮只读源码、规范和工作区基线并编辑文件。没有运行 Python、命令行帮助、静态检查、pytest、数据生成、参考回放、dry-run、真实生成、训练、恢复、评测或基准。测试执行数为 0，通过、失败与跳过计数均无运行报告。Loss、梯度、范数、优化器状态、参数变化、RNG、显存、吞吐、实际耗时及性能变化均无实测值。

**最终为 BLOCKED，验收待执行。** 后续需依次确认工程用例、环境可解性、模型自主生成、真实参数更新、恢复、普通中文回归和冻结泛化。未证明实际学习或能力提升。未下载模型或数据、调用外部模型、启用云资源、替换正式检查点、启动正式训练或推送远程仓库。
