# 训练实现与离线命令

以下命令在 WSL 项目根目录执行，使用已装依赖的 Linux Python。SRC 指向原生 nanochat 模型目录，STEP 为已发布步数。所有输出使用新目录。演示使用一层、32 维、上下文 4096 的随机初始化模型。完整训练请另选合格的基础权重。

```bash
export NANOCHAT_OFFLINE=1 NANOCHAT_DENY_EXTERNAL=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m scripts.agent_data generate --output zh --template-version zh-v3 --sample-count 240 --seed 42
python -m scripts.agent_data check --input zh
python -m scripts.agent_pipeline --config runs/agent_cold_start.json --source-dir "$SRC" --source-step "$STEP" --data zh --output-dir cold --run
python -m scripts.agent_micro --source-dir "$SRC" --source-step "$STEP" --output-dir micro
python -m scripts.agent_resume_check --data micro --device cpu --output-dir exact-cpu
python -m scripts.agent_resume_check --data micro --device cuda --output-dir exact-cuda
python -m scripts.agent_reward_check --source-dir cold/agent_sft --source-step 4 --device cuda --report reward.json
```

micro 是单个两步任务的链路诊断。它先训练 200 步 SFT，再让模型自由采样 4 步。resume_check 的子进程只在完整发布后模拟退出，结束码 75 为计划中断。它用真实生成计算轨迹与梯度摘要，不给模型提供正确动作。两种实验的 KL 配置不同，不能跨实验比较最终权重。

## 可选阶段

```bash
python -m scripts.agent_data distill --input zh --output kd --role teacher --teacher-format qwen --source-dir "$TEACHER" --source-step 0 --device cpu
python -m scripts.agent_pipeline --config runs/agent_tool_smoke.json --source-dir "$SRC" --source-step "$STEP" --data zh --kd-data kd --stages agent_sft agent_kd agent_dpo --output-dir align --run
python -m scripts.agent_train --source-dir cold/agent_sft --source-step 4 --train zh/agent/train.jsonl --validation zh/agent/dev.jsonl --output-dir policy --agent-audit --agent-curriculum runs/agent_curriculum_dev.json --steps 100 --group-size 4 --reply-budget 192 --episode-budget 1024 --device cpu --prefetch-groups 0
python -m scripts.rlvr_train --source-dir micro/cold --source-step 200 --train micro/train.jsonl --validation micro/dev.jsonl --output-dir joint --device cpu --steps 4 --lr .0001 --group-size 8 --accumulation-steps 2 --reply-budget 48 --temperature .65 --dynamic-retries 2 --verifier mixed --joint-policy --kl-coef .01 --kl-target .02 --policy-epochs 2 --max-policy-lag 1 --turn-discount .95 --joint-rollout-audit --attention-backend sdpa --cuda-graph off --seed 42 --save-every 1 --data-guard reject
```

KD 仅在 train 和 dev 都有合格样本时可用。原生教师省略 --teacher-format qwen。scripts.kd_generate.generate 负责本地 Qwen 解码，data.agent_zh.distill 逐轮验证。普通 DPO 不变，Agent 使用相同历史前缀分叉的局部动作。课程序列级别 0–9，按 dev 每 10 步评估一次，阈值 0.7，保留基础和困难回放。测试切片不用于晋级。Joint 多域示例见 runs/joint_control.json，需要对应本地语料。不要将测试集传给训练命令。
