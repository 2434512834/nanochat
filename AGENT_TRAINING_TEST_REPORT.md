# Phase-12 测试记录

WSL Linux，Python 3.10，PyTorch 2.9.1+cu128，RTX 4060 Ti。使用本地依赖和独立工作副本。未执行大规模训练或远程发布。基线 Agent 与 Joint 142 通过。不同命令覆盖范围重叠，不能累加。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export NANOCHAT_OFFLINE=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled
python -m pytest -q tests/test_agent*.py tests/test_joint_control.py tests/test_rollout_snapshot_memory.py tests/test_readout.py tests/test_policy_algorithms.py tests/test_reward_system.py --tb=short --junitxml=target.xml
python -m scripts.agent_smoke --output-dir smoke
python -m pytest -n 2 --dist loadfile -q --tb=short --junitxml=full.xml
env -u CUBLAS_WORKSPACE_CONFIG python -m pytest tests/test_muon_chunk_oracle.py -q --tb=short
```

|范围|通过|失败|其他|
|---|---:|---:|---|
|最终专项|208|0|20.66 s|
|smoke 内部测试|166|0|自由生成无信号，整体 BLOCKED|
|全仓快照|6034|2|106 跳过、5 预期失败、48 子测试通过，704.65 s|
|Muon 独立复测|12|2|18.31 s|

全仓运行开始后补充了本地教师入口，最终专项单独重跑。全仓未通过。test_muon_cuda_vs_svd[7-256-64-3-64] 和 test_muon_after_reduction_cache_pressure 在第 4 步、未切块路径相对 FP64 参数误差 1.1158635485636982e-5，门槛 1e-5。独立诊断扁平索引 10577 占平方误差 99.95%，差值 7.636586e-5，条件衰减幅度 7.636059e-5。与衰减掩码分支差异相符，根因尚未完全确认。工作区原有优化器和相应测试已有改动，未修改两者或放宽门槛。见 full.log、muon.log 和 muon-diagnostic.log。

## 工程与训练证据

- test_agent_phase12 覆盖六类新增视图、伪成功、公共提示隔离、课程晋级和正式配方、CPU/CUDA 自由采样、取消预取与两条 SFT 路径的决策掩码。test_agent_dataset、test_agent_protocol_v2 覆盖泄漏、错误、反事实、权限和环境隔离。test_joint_control 覆盖域控制、保留与恢复。
- 受控轨迹验证 SFT、DPO、RLVR 真实反传和恢复。随机模型自由采样的 4 个候选奖励全零，更新被拦截。两类结果分开见 smoke/agent_training_checks.json。中文 SFT 另完成 4 步，验证损失约 5.586790 → 5.586482。
- 目录小任务 200 步冷启动后，模型自主采样 96 局，4 次更新各验证成功 4/32、6/16、3/24、5/24，梯度范数约 3.826、5.494、4.457、7.551。另跑 Joint CPU 单任务 4 个外层步骤，每步两轮策略训练。多域真实混训收益 NOT_VERIFIED。
- scripts.agent_resume_check 启用 KL 0.01。CPU 和 CUDA 各自比较连续 4 步、2+2、1+1+2、预取 2 四条路径。每步按值检查模型和优化器存档含 RNG，检查完整审计轨迹、记录的奖励及优势统计、对数概率与梯度摘要。忽略计时、内存和随机事件标识。每条路径均有 4 次已提交更新，比较通过。未对跨设备相等、课程与 Replay 同时开启的自由恢复、任意线程数及多卡作保证。
- 两设备的批量 1/8 读出全部被测量最大绝对差 0。性能数据见 [基准](AGENT_TRAINING_BENCHMARK.md)。12 份隔离进程日志记录 IP_ATTEMPTS 0，覆盖评测、通用探针、Joint 与批量读出。offline.py 用 Python 审计钩子拦截 IPv4/IPv6 connect、sendto，未改宿主网络。该检查不覆盖独立原生进程的系统调用。
- 相关路径 git diff --check 通过。未提交、未推送。仅专项范围可标 ENGINEERING_PASS。
