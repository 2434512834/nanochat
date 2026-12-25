# 修改前记录

2026-12-25，main 与本地 origin/main 同为 61bdeefd5168c038fe7a8721ec1eb1b48df706f4。已有 31 个跟踪文件变化、429 行增加和 45 行删除。跟踪差异 SHA-256 为 da1676105cca9a714791c36d0f58a20246111584eb2b558365f0d7b5f1f7c010，云端一致。保留未跟踪的 DSA 脚本、历史报告、模型、实验数据、备份及本机连接文件。读取 AGENTS、回归规范、历史生命周期、DSA、角色与 D32 记录。Linux 临时副本 /hy-tmp/lifecycle.9UW8xW，Python 3.11.10，PyTorch 2.9.1+cu128，单 A800，测试进程 OMP=1。不运行付费训练与正式长训。

目标和现状：实际 a800 --no-teacher --plan 解析出七段各 100 步，单窗口上限 1740800。已有可选总监督下限，未强制正式配方提供预算，也未约束主任务。推测回放能替代主任务触发达标，长序列同理。另查配置冻结、奖励验证、严格隔离、分块优化器误差。

路径为 runs → launch_text / formal_plan → training_cycle → mid_train → stage_pipeline → stage_train → CorpusWindows / FairSampler → GPT 损失 → StageGroup → 优化器 → exposure → checkpoint → promotion → strict。预计影响这些路径的预算、验收及测试，保留旧格式与训练目标。九类历史风险重点是预取提前计数、掩码误计、跨进程重复、错误认可短文与恢复错位。先做反例和控制组，再验证实际入口、断点、数值与联合回归；失败留档，精度阈值不变。
