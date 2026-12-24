# 分层验收与复跑记录

本报告绑定 [总审计中的本地内容清单](FULL_REPOSITORY_AUDIT.md)。 **工程回归 PASS WITH LIMITATIONS。正式训练与发布验收 BLOCKED。** 各次执行采用独立目录，主回归与追加的后端、真实权重、推理增量按用例名去重。没有将不同版本的重复执行累加。

## A. 自动化回归

本地 WSL2，Python 3.12.3、PyTorch 2.9.1+cu128、CUDA 12.8、Triton 3.5.1，4060 Ti 16 GB。使用独立 Linux 目录的本地字节副本运行测试。启动器和真实 Parquet 检查直接在项目目录执行。用例和跳过项见 [tests.json](outputs/deep_text_audit/tests.json)。

|运行|快照|通过|失败|跳过|秒|
|---|---|---:|---:|---:|---:|
|主回归，tests 与两组数据测试|08f4f15e|2012|0|36|535.46|
|FLA 0.6.2 和 xlwt 1.3 的补测，含重复项|08f4f15e|25|0|0|5.74|
|独立离线 Qwen3-0.6B 环境|08f4f15e|26|0|0|323.81|
|历史文档测试，独立收集|08f4f15e|7|0|0|1.16|
|本地虚拟操作及目录任务，禁用版本库操作|08f4f15e|11|0|0|5.30|
|交付版 Top-p、引擎、CLI、评测、KV、RL rollout、端到端|49f020ad|222|0|0|34.93|
|按完整类名和参数化用例名去重|以上|**2076**|**0**|**1**|不合计|

唯一剩余跳过为 test_attention_fallback 的 fa3-gqa-fp16-padded-head，当前项目在该路径只允许 BF16。主测中的 8 个 FLA、26 个真实 Qwen 和 1 个 xlwt 缺项均补跑。明确排除 test_git_snapshot.py 和 test_vision_chat.py，前者超出用户指定范围，后者属图像流程。Qwen 环境产生 22 条警告，含 bitsandbytes 对 PyTorch 内部 API 的未来弃用提示。Qwen3 是独立兼容分支，不能用它替代 Qwen4 教师验证。

此前 60d96650 版本回归 1988 通过、38 跳过。636553fc 版本修复峰值继承后，原合成 16 步 SFT 仅获得约 5.30 的验证 CE，32 条候选没有奖励差异，出现 **1 失败、67 通过**。系统拒绝该 RLVR 更新。为同一合成题提供 256 步 SFT 预算，保留初始权重、学习率、奖励条件和所有更新断言，另加每组峰值与真实中断恢复检查。29bf72c8 定向 66 通过，后续主回归和交付增量均复测。调整仅影响诊断夹具。

## B/C. 数学和参数更新

独立 FP64 逐头参考覆盖 4 种情形×4 步。最大绝对差为 logits 5.788e−8、CE 7.322e−7、梯度 7.438e−8、累计参数变化 2.806e−7。完整梯度范数和每步更新见 [模型审计](MODEL_MATH_AUDIT.md)。AdamW 的矩与偏置校正、Muon 的 SVD 多项式对照见 [优化器审计](OPTIMIZER_AUDIT.md)。BF16 低精度累加可停滞。FP16 原始 CE 的无穷损失已修复，详见 [精度审计](PRECISION_AUDIT.md)。

## D/E. 两条真实入口的不同判据

- CPU FP32 隔离链从 BPE 280 开始。训练 BASE 步 1 后发 SIGTERM，重启后到步 2，两步有效监督 47 和 45。新进程从原父项接续 CPT 一步、SFT 256、文本 KD 一步、RLVR 一步、DPO 一步，检查每个阶段至少一个参数改变、模型可重载及输出 ID。合成回答是常量 2，最后的未见提示 1/1。此结果只证明流程，未证明通用正确率。见 [轨迹记录](outputs/deep_text_audit/cpu_chain.json)。
- CPT 验证 CE 从 5.581371 到 5.581351，蒸馏 1.031595 到 1.030963，RLVR 的验证损失 1.030913 到 1.030357，DPO 损失 .693147 到 .692870，偏好准确率由 .5 到 1。验证题极少，单次改善没有统计显著性。
- 真实 RTX 配方另起空目录，BPE 32768、BF16、单卡 GQA、独立文档、SDPA，关闭编译。20 步 40,844 个监督目标，19 张量全部变化。BPB 在 0、10、20 步为 3.409313、3.331637、3.248118。**只评分 5 篇、17,995 字节**。峰值分配 2,555.71 MiB、保留 2,708 MiB。更新事件时长合计约 9.70 秒，约 4,209 有效 token/s，未含全部准备和评测。未启用完整梯度遥测，不能从这份记录推断每步梯度范数。见 [实卡证据](outputs/deep_text_audit/rtx.json)。
- 该模型进入实际评测，中文能力 1/15，中文多轮 3/84，低于 .60 和 .50。以退出码 1 拒绝，未产出已晋级结果。没有跳过门槛将此模型送入后续训练。实际 Qwen4 离线包在三脚本中已通过校验，前轮独立试验见 [前轮资料](LLM_FULL_AUDIT.md)，此次正式路径未跑至该阶段。
- 单卡 A100、A800 及 RTX 4090、5090 做计划解析、合法性检查或共享输入验证。缺少这些硬件的真实训练记录。外部 22 项开发与封存测试只有合同回归，没有用真实独立报告放行。

## F. 中断和故障

BASE 连续四步与 2+2 分进程恢复，CPU 上逐步对齐损失、LR、权重、优化器、RNG、采样游标和末次 BPB。Gloo rank 退出、写入失败、元数据发布前强退、NaN、Inf、损坏 Parquet、优化器破坏、配置冲突与模拟 CUDA OOM 已验证旧提交保留。真实 GPU 故障与断电尚未注入。详见 [故障矩阵](CHECKPOINT_RESUME_AUDIT.md)。GPU 注意力、FLA 和采样性能对照见 [后端报告](ATTENTION_INFERENCE_AUDIT.md)，没有同规模正式长训的修改前后 A/B。

## WSL 复跑要点

以下示例要求项目目录、已有离线依赖和独立缓存。主测试使用已安装的 ijson、openpyxl、jsonschema、xlrd 等读取依赖。测试进程默认禁用外部追踪，训练记录器的版本库查询在隔离环境中禁用。

```bash
export PATH="$HOME/.venvs/nanochat-fa2-cu128/bin:$PATH"
export PYTHONPATH="$PWD/data:$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 WANDB_MODE=disabled HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export NANOCHAT_TRAIN_PYTHON="$(command -v python)" NANOCHAT_4060_PYTHON="$(command -v python)"
export NANOCHAT_RUN_SFT_TRAJECTORY=1 NANOCHAT_RUN_PRECISION_MATRIX=1 NANOCHAT_RUN_CAMPAIGN_SMOKE=1
export NANOCHAT_TEST_TEXT_CHAIN=1 NANOCHAT_TEST_FA3_RELOAD=1
RUN="$(mktemp -d)"
export NANOCHAT_BASE_DIR="$RUN/runtime"
python -m pytest -q -ra -p no:cacheprovider tests data/tests data/data_auditor/tests \
  --ignore=tests/test_git_snapshot.py --ignore=tests/test_vision_chat.py \
  --ignore=tests/test_agent_environments.py --ignore=tests/test_repository_task.py --junitxml="$RUN/main.xml"
python -m pytest -q tests/test_agent_environments.py tests/test_repository_task.py
python -m pytest -q docs/audit_20261215/test_audit.py
PYTHONPATH="$HOME/.venvs/nanochat-fla-0.6.2:$PYTHONPATH" python -m pytest -q tests/test_full_sequence.py data/tests/test_data_reader.py
mkdir "$RUN/qwen"
QWEN_REGRESSION_DIR="$RUN/qwen" QWEN_REGRESSION_DATA=/mnt/d/LLM数据集/LCCC-base-split \
 QWEN_REGRESSION_STEPS=3 QWEN_STRESS_REQUESTS=64 NANOCHAT_OFFLINE=1 \
 "$HOME/.local/share/qwen3-fixed/qvenv/bin/python" -m pytest -q tests/test_qwen_live.py
python -m pytest -q tests/test_{nucleus_sampling,engine,chat_cli,generation_config,chat_eval_report,gsm8k_reward,training_generation,chat_rl_rollout,kv_cache_gpt,text_curriculum_smoke}.py
for sh in 4060_full A100 A800
do
  bash -n "runs/$sh.sh"
  bash "runs/$sh.sh" --plan | python -m scripts.audit_text_lr
  bash "runs/$sh.sh" --stage-data
done
TORCH_COMPILE_DISABLE=1 NANOCHAT_OFFLINE=1 bash runs/4060_full.sh --run --run-dir "$RUN/rtx"
```

最后一条使用真实显卡及训练预算。测试当前权重质量未达门槛时，非零退出是必要的保护。

## 交付快照复核

在 49f020ad 版本另建空目录复跑真实 RTX 同一计划，见 [实卡复测](outputs/deep_text_audit/verified_rtx.json)。最终 ID 为 `eb804b7c9f1a414db7619cd032141a88`。重新训练的 19 个张量相对于本轮第一次实卡运行终点，最大绝对差为 0。20 步合计 8.013 秒，约 5097 有效 token/s，3 次 BPB 和峰值显存相同。相比前一次计时，吞吐高约 21.0%，时间短约 17.4%，两次机器负载与缓存不同，不能归因为代码优化。两次门槛结果一致，复测确认没有 promoted.json 或 training_candidates.json。不据此承诺其他 GPU、数据和断点的位级一致性。

[交付版 CPU 新进程复测](outputs/deep_text_audit/verified_chain.json)同样得到 CPT、KD、RLVR、DPO 验证指标及末题 1/1。离线 Qwen3 3 步 GRPO 兼容性测试另记录了 18 组尝试、15 组跳过。恢复对照通过并不说明这种采样效率适合正式对齐。
