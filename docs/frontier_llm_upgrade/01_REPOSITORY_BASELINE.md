# 基线与修改前验收计划

2026-12-25 16:48 UTC+8。GitHub API 与 git fetch --no-tags origin main 核对，HEAD、FETCH_HEAD 和 origin/main 均为 ce3656fa8eedbbd4c56006c91279eadbd35d64ea。未合并、重置、推送或清理。原工作区七项跟踪修改为 实验报告/训练性能与显存/d32_a800_acceptance.md、docs/审计/facts_review_20261225.md、nanochat/attention/dsa.py、nanochat/optim.py、scripts/indexer_train.py、tests/test_group_advantages.py 和 tests/test_indexer_observer.py，另有未跟踪测试与实验。[初始状态](../../outputs/frontier-1645/git-before.log) 含清单。期间另见 tests/test_sft_trajectory.py 等并行变动。以 [903 项 LF 内容哈希](../../outputs/frontier-1645/before.sha) 为被测输入边界，不主张当前工作区或整个远端一致。保留改前 DSA 副本。只在必要位置插入新路径。

本地 WSL 无可用发行版。项目 Python 在现有 Linux 云端隔离目录 /hy-tmp/nanochat-frontier-1645 执行，before 只作基线，current 接收必要增量。py3.11.10、torch 2.9.1+cu128、Triton 3.5.1、pyarrow 27.0.0、flash-attn 2.8.3、驱动 535.104.05。A800 80GB PCIe 初查 81046 MiB 空闲，数据盘余 89759567872 B。GPU 另批最多 30 分钟，限单卡开发。禁止正式训练和质量长训。分布式只开发，不运行 CPU 或 GPU 分布式验证。

已查 AGENTS、回归规范、已有历史审计、训练优化和 D32 系列报告、首批受控实验及新工作区。中文 0/21 与数据污染为历史线索。现有 Python 训练入口、测试和注册表优先。初次隔离 CPU 基线 80 通过、2 跳过。分组边界已修复。合成记忆提示词规则可命中 2000/2000，需独立排除标签捷径。未核实的根因仍属假设。

## 修改、风险和准入

1. 数据合成 → 角色与事实生成 → 训练材料和评测 → strict_run 及外部逐题证据。影响 data/capability_tasks.py、eval 与测试。旧版必须可复现。新语义与数据切分、覆盖、非法结构、来源和完整性独立验收。不能将规则命中计为模型能力。
2. scripts.prepare_formal_data → formal_plan / launch_text / training_cycle → MID/CPT 或 chat_sft 离线配方 → 本地源混合、打包、有效监督计数、训练与恢复。预算不足、文档重复、配置继承、旧 CLI 与正数步数冲突是风险。覆盖 0 至 512 边界和真实短程更新，拒绝用输入量替代有效监督。
3. scripts.base_train → training_cli、model_scale、GPT、DSA.forward → _select → 直通偏置、SDPA → 反向重算 → 有效监督归一、MuonAdamW → RunRecorder、checkpoint_manager → 新进程。首测原路径，再试限额内查询块。禁改原显存守卫、KV 与正式默认。新增风险为浮点归约、稳定并列、全可见行、掩码漏看、梯度断链、临时张量膨胀和恢复配置漂移。覆盖短长、分段、窗口、梯度、真实更新、4 对 2+2、100 对 50+50、计时和显存。未通过的候选不得默认启用。精确测试不放宽，单层结果不代替整模。
4. 分布式专属启动 → 训练配置与拓扑 → 执行与显存预检 → 恢复身份。关心单卡误启动、集合通信顺序、完整矩阵 Muon、状态切分与错误传播。按用户要求仅编写代码和未来验收入口，不执行。
5. 架构预检复用 meta 构建、训练与评估现有入口。避免复制模型实现或修改词表。容量估算区分实测、假设、下界和未知，不根据可构建推断学习效果。奖励、工具和视觉按原入口独立复核。

九类历史风险包含 CUDA 生命周期、数值、监督与更新、采样与上下文、KV 和内核、检查点、数据与词表、分布式与优化器、性能。新功能优先独立开关、保留旧版、失败关闭。原始命令、失败与范围随最终报告保存。
