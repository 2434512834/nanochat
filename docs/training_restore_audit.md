# 旧分支与训练暂存改动复核

基线 main db6ad5e，工作区已跟踪文件干净。旧分支 a121118 有 11 项独有提交，主线另有 5 项。暂存 14e649f 基于旧分支。先复现问题，再验证损失、梯度、更新、数据身份、恢复和性能。没有整分支覆盖。旧 A1 换名实验报告 SWAP.md 的长文双问仍为 0/64，拒答退化，没有采用该训练方案或模型。未重训 A1。

## 变更、风险与验证

- P1。chat_sft → frozen_task_map → 采样与续训。旧逻辑在每轮开始过滤候选，同轮内仍可突破重复内容上限。逐次核对并在发生跳过时把顺序纳入数据身份。无跳过保留旧摘要。进程中断后参数、优化器和各 rank 状态与连续训练逐位相同。
- P1。RLVR rollout、chat_rl、Qwen GRPO → group_advantages。同分非零奖励经均值舍入产生伪信号。精确同分先平移，防止空更新，保留非有限错误。通过同分、微差、空组和真实 RLVR 入口测试。额外归约有成本，未测 RLVR 端到端吞吐。
- P1。stage_train → make_objective → completion_logps。在 softmax 前屏蔽忽略位置，避免反向 NaN。教师总权重溢出时缩放求和。开启数据防护的 CPT 用整文归一化指纹拒绝验证泄漏，空白或兼容字符不同的同文也会拒绝。
- DPO、IPO、SimPO 可选 `--skip-prompt-logits`。保持完整上下文，按已移位的首个监督位置切片。诊断平均分差、平局率不参与保留门槛。蒸馏沿用 `--kd-active-only`，包括回复内部掩码。两项开关都进入恢复契约。20 训、6 验的 Qwen4 样例通过清单、编码与遮罩校验，仅供流程验证。
- 基线旧测试中 14 个 completion 用例和 16 个奖励或采样用例失败，包含主线缺少选项、旧测试接口差异。蒸馏测试改用已有接口，显式断言仅投影三个有效位置。没有放宽数值容差。

## 实测

WSL Linux，Python 3.12，PyTorch 2.9.1+cu128，RTX 4060 Ti。设置 OMP_NUM_THREADS=2、MKL_NUM_THREADS=2、PYTHONPATH=. 和 NANOCHAT_RUN_SFT_TRAJECTORY=1。以下四组分别通过 112、14、24、19 项，0 失败、0 跳过，含重复执行。最后一组有 TF32 未启用提示。

```bash
python -m pytest -q tests/test_completion_training.py tests/test_group_advantages.py tests/test_sft_recipe_resume.py tests/test_mix_calibration.py tests/test_review_sft_history.py tests/test_review_dpo_pair.py tests/test_stage_training.py tests/test_quality_routes.py tests/test_qwen4_teacher.py tests/test_verified_bonus_only.py tests/test_cpt_routes.py
NANOCHAT_STAGE_TEST_DEVICE=cuda python -m pytest -q tests/test_completion_training.py
python -m pytest -q tests/test_review_dpo_pair.py tests/test_online_reward.py tests/test_joint_control.py
python -m pytest -q tests/test_parallel_stage_routes.py tests/test_stage_prefetch.py tests/test_stage_graph.py
python -m experiments.performance.completion_ab
```

覆盖 CUDA 预取与图重放、非有限值、真实训练、DPO 和蒸馏断点恢复、数据与分词、双进程 Gloo CPT。没有改动采样生成或 KV 缓存接口，未做专项长上下文、全仓回归、多卡 NCCL 或完整长训。

## 单卡对照

随机小模型，512 位置中前 448 个无监督，40 步计时，三轮中位数。legacy 为旧打分，default 为当前完整投影，suffix 为可选后缀投影，active 为主线已有蒸馏稀疏投影。后三列比较首步梯度和最终参数、Adam 状态与各自首轮基准的最大绝对差。CPU 和 GPU 为百分比，短运行采样仅供参考。

|模式、精度、路径|监督 token/s|峰值 MiB|秒|CPU|GPU|末步损失|首步梯度范数|输出头更新范数|梯度差|参数差|Adam 差|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|dpo,float32,legacy|1790.7|418.36|2.8592|106.19|97.241|0.24257|9.0641|0.9167|0|0|0|
|dpo,float32,default|1917.6|418.36|2.67|101.05|97.222|0.24257|9.0641|0.9167|0|0|0|
|dpo,float32,suffix|8251.6|266.63|0.62049|109.03|70.5|0.24257|9.0641|0.9167|1.8626e-9|3.837e-7|3.7253e-9|
|dpo,bfloat16,legacy|1888.2|400.89|2.7116|104.85|97.357|0.24288|9.0749|0.9157|0|0.000011914|0.0000074664|
|dpo,bfloat16,default|1979.2|400.9|2.5869|101.86|96.692|0.24287|9.0749|0.9157|0|0.000021628|0.0000096541|
|dpo,bfloat16,suffix|8372.6|242.53|0.61152|100.05|66.333|0.24289|9.0749|0.9157|0.0000013662|0.00016299|0.000016466|
|distill,float32,default|5209.9|325.56|0.49137|101.86|60.2|4.798|1.002|0.94647|0|0|0|
|distill,float32,active|6179.4|243.78|0.41428|109.04|40.75|4.798|1.002|0.94647|1.3797e-10|1.3411e-7|3.7253e-9|
|distill,bfloat16,default|5702.7|316.2|0.44891|103.09|63.8|4.7981|1.0019|0.94581|0|0.0000098461|0.000012182|
|distill,bfloat16,active|5768.1|242.53|0.44382|103.11|36.4|4.7981|1.0019|0.9458|0.0000038073|0.00005545|0.000016019|

相对当前完整投影，FP32 DPO 后缀吞吐约增加 330%，峰值下降 36%。各组八个贪心生成 token 一致。BF16 参数不逐位相同，后缀路径保持默认关闭。未证明长期收敛或模型能力提升。

**PASS WITH LIMITATIONS**。仅限以上案例。
