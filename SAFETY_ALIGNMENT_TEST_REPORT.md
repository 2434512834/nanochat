# 测试与失败复盘

WSL Linux，主环境 Python 3.10.20、Torch 2.9.1+cu128、RTX 4060 Ti。测试使用独立 Linux 副本，OMP/MKL 1 线程，离线模式和 CUBLAS_WORKSPACE_CONFIG=:4096:8。代码未提交或推送。测试范围为相关回归，未重跑全仓及历史 Muon 数值问题。

```bash
python -m pytest -q tests/test_fixed_eval.py tests/test_evidence_training.py tests/test_strict*.py tests/test_reward_system.py tests/test_preference*.py tests/test_stage_training.py tests/test_stage_exact_restore.py --tb=short
python -m pytest -n 3 --dist loadfile -q -rs tests/test_safety*.py tests/test_fixed_eval.py tests/test_evidence_training.py tests/test_strict*.py tests/test_reward_system.py tests/test_preference*.py tests/test_stage_training.py tests/test_stage_exact_restore.py tests/test_agent*.py tests/test_chat*.py tests/test_stage_adamw_restore.py tests/test_stage_prefetch.py tests/test_stage_input_integrity.py tests/test_stage_preflight_sampling.py tests/test_policy_algorithms.py tests/test_rollout*.py tests/test_joint_control.py tests/test_continual.py tests/test_training_cycle.py tests/test_online_reward.py tests/test_readout.py tests/test_offline_preflight.py tests/test_review_dpo_pair.py tests/test_text_evidence.py tests/test_checkpoint_manager.py --tb=short --junitxml=frozen.xml
~/.venvs/nanochat-py312/bin/python -m pytest 'tests/test_stage_prefetch.py::test_high_low_watermarks[True]' -q -rs
```

|运行|通过|失败|跳过|说明|
|---|---:|---:|---:|---|
|修改前相关基线|114|0|0|32.47 秒|
|第一次大范围运行|792|1|1|另 6 子测试通过|
|冻结副本重新运行|794|0|1|含 96 项安全测试和新增真实入口，另 6 子测试通过，88.61 秒|
|Python 3.12.3 补测|1|0|0|3.10 缺 memfd_create，单跑原用例 1.33 秒|

第一次大范围运行时同步新脚本触发 chat_rl 归档一致性保护，报 source changed while archiving。该节点独立通过，随后冻结源码整组复测。另一次 CPU RLVR 子进程曾因同步中的 stage_train 与 stage_options 版本不匹配缺失 rollout_resume_settings，恢复一致副本后在 cpu-rlvr-retest 重新完成三组。未覆盖失败产物。最终共享入口与测试副本逐文件比对一致。Ruff 检查新增 Python 文件通过，相关 git diff --check 通过。

## 真实执行

对照命令见 [实现](SAFETY_ALIGNMENT_IMPLEMENTATION.md)。CPU 和 CUDA 的 SFT、DPO、RLVR 各跑连续 4、2+2、1+1+2，发布完整检查点后进程退出再加载。每步比较训练输入和标签摘要、样本顺序、掩码、学习率、损失、梯度摘要、实际权重和优化器存档含 RNG、奖励序列、优势、课程与回放状态及训练清单。剔除耗时与资源观测值。所有同设备对照精确一致。未使用数值放宽。不同设备之间未要求相等。专项预取保持零，独立 Agent 预取测试在相关回归内，安全训练非零深度未开启。

|设备|第4步损失|梯度范数|参数变化量|
|---|---:|---:|---:|
|CPU SFT|5.588979|2.823092|0.000761|
|CPU DPO|0.693506|1.876481|0.000674|
|CPU RLVR|−0.108253|0.867102|0.000737|
|4060 Ti SFT|5.588978|2.822416|0.000761|
|4060 Ti DPO|0.693505|1.876647|0.000673|
|4060 Ti RLVR|0.290474|3.266949|0.000810|

另跑独立 IPO、SimPO、奖励头、验证后蒸馏、普通回放、SFT 后 DPO。256 步 CPU SFT 抽到 55 个不同 ID、54 个类别。监督 token 包含安全集 2829、普通回放 719，实际回放 20.27%。未穷尽所有训练样本。19 份隔离进程日志显示 IP_ATTEMPTS 0。审计钩子记录 Python IPv4/IPv6 connect 和 sendto，未做操作系统抓包。未变更宿主网络。

## 回归风险结论

CUDA 流与生命周期沿用 stage_prefetch 测试，未改 KV、编译或数学路径。数值检查真实梯度、奖励与参数变化。更新语义检查零优势和无效响应。采样检查回放比例和恢复顺序。数据检查跨区身份、方向颠倒和篡改。检查点覆盖连续与多次重启。分布式沿用相关测试，Safety 多卡 NOT_VERIFIED。性能为单次窗口测量。正式安全能力、正式训练预算、人工专业审核及自动晋级为 BLOCKED。
