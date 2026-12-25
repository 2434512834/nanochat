# 阶段、资源与命令

所有命令供后续在 WSL Linux 中单独启动。本轮未运行。请先准备[首页](README.md)中的本地数据与检查点，激活项目环境，并选择独立输出目录。所有模板数值只是起点，能否容纳实际模型和词表、上下文、学习率与门槛是否合适仍需定向验收。

## 数据和预览

```bash
export NANOCHAT_OFFLINE=1 NANOCHAT_DENY_EXTERNAL=1 WANDB_MODE=disabled
python -m scripts.agent_data generate --output out/agent-304 --sample-count 304 --seed 42
export DATA=out/agent-304
python -m scripts.agent_data check --input "$DATA"
python -m scripts.agent_eval "$DATA/agent/dev.jsonl" --mode replay --report out/reference-dev.json

plan=(python -m scripts.agent_pipeline --config runs/agent_tool_formal.json
  --profile 4060ti --source-dir "$MODEL" --source-step "$STEP"
  --data "$DATA" --output-dir out/agent-cycle)
"${plan[@]}" --dry-run
```

流水线缺省是只读预览。`--manifest-sha256` 可固定已存档的原包清单摘要。预览载入本地绑定词表，做切分审计、文件指纹比对和逐例编码。打印阶段顺序、输入绝对路径、行数、最大输入长度、参考目标 token、估算训练量、参数、资源、输出位置和验证门槛。当前阶段的父模型是前一个通过门槛的训练阶段。RLVR 只给生成上限，有效策略 token 取决于真实奖励。预览未验证模型前后向、完整权重、实际显存或性能。

## 正式训练和恢复

以下两个命令按需择一。`--run` 才会训练。恢复命令使用相同计划，从最近已发布的有效更新继续。冻结的 `plan.json` 和 `pipeline.json`、课程及混合权重都必须一致。超过门槛的退化会阻止后续阶段晋级。评测报告不覆盖旧文件，已完成的独立评测可另选新目录执行。

```bash
"${plan[@]}" --run
"${plan[@]}" --run --resume
```

默认正式顺序为 Agent SFT、规则或本地示范 KD、动作 DPO、交互 RLVR、Agent dev 评测。若规则 KD 与 SFT 数据相同且不希望重复曝光，可以省略 KD。`--stages` 可指定任意有序子序列，起点可以是已存在的 BASE、普通 SFT 或任一 Agent 阶段检查点。只做 RLVR 同阶段恢复时仍须提供原始父检查点，不能用中途权重替换父模型。

```bash
"${plan[@]}" --stages agent_sft agent_dpo agent_rlvr agent_evaluation --dry-run
"${plan[@]}" --stages agent_kd --kd-data out/local-kd --dry-run

python -m scripts.agent_pipeline --config runs/agent_tool_formal.json --profile 3090 \
  --source-dir "$MODEL" --source-step "$STEP" --data "$DATA" --output-dir out/agent-with-general \
  --stages general_sft agent_sft agent_kd agent_dpo agent_rlvr mixed_alignment agent_evaluation general_evaluation \
  --general-train "$ZH_TRAIN" --general-dev "$ZH_DEV" --general-suite "$ZH_SUITE" --dry-run
```

`ZH_TRAIN` 和 `ZH_DEV` 为本地普通中文多轮 messages JSONL，`ZH_SUITE` 为独立的 `scripts.zh_eval` 格式普通中文套题。混合阶段采用 Agent dev 门槛。选择普通中文评测时，分开评估初始和末尾模型并输出 `general_before.json` 与 `general.json`。如需分开控制中文来源，可设置 `--general-task NAME TRAIN` 多次，配方中 `mixed_alignment.token_weights` 必须同时包含 `train`（Agent）、`general`（主中文集）和所有 NAME。示例权重可取 Agent 20、对话 25、指令 20、阅读 15、数学 10、文本处理 10。额外来源请合并准备独立的通用留出集。

### 可选 BASE

已有父模型时无需此阶段。如需从本地数据开始，`--base-stage` 取代 `--source-dir / --source-step`，且 `base` 必须排首位。该文件指定已含 `tokenizer` 的本地 `base_dir`、新模型 `tag`、`steps` 和 `scripts.base_train` 的 `args`。沿用 `training_cycle.train_direct` 和 BASE 的专用恢复逻辑。请使用已经审核的本地 BASE 参数，以下为格式示例。

```json
{
  "base_dir": "/path/to/local/nanochat-data",
  "tag": "agent-base-exp",
  "steps": 4,
  "args": ["--dataset-path=/path/to/base-data", "--depth=4", "--max-seq-len=2048",
           "--device-batch-size=1", "--total-batch-size=2048", "--eval-tokens=2048",
           "--core-metric-every=-1", "--device-type=cpu", "--cuda-graph=off"]
}
```

```bash
python -m scripts.agent_pipeline --base-stage "$BASE_STAGE" --stages base agent_sft \
  --data "$DATA" --output-dir out/fresh-agent --dry-run
```

## 模板与新增参数

| 模板参数 | 解释 |
|---|---|
| `runs/agent_tool_smoke.json` | CPU、FP32、内存数据，默认 4 步 SFT 与 1 步 DPO。仅轻量验收脚本会在测试中构建微型随机模型 |
| `runs/agent_tool_formal.json` | 默认单卡 A800，磁盘样本。按 `--profile cpu/4060ti/3090/a800` 选择 CPU、16 GB、24 GB 或 A800 配置。GPU 配置使用 BF16、SDPA、关闭 CUDA Graph |
| `batch_size`、`gradient_accumulation` | 阶段训练器逐序列前向，两者乘积为每次更新采样的序列或组数，不会分配同等大小的并行批张量 |
| `sequence_length`、`precision`、`gradient_checkpointing` | 传给 `--max-seq-len`、`--compute-dtype` 和 `--recompute`，按源模型能力调整 |
| `group_size`、`max_steps`、`reply_budget`、`episode_budget`、`rollout_workers`、`prefetch_groups`、`max_tool_calls`、`max_retries` | 分别限制组大小、轮数、单次与单局生成、并发、预取、调用及重试 |
| `seed`、`steps`、`save_every`、`lr`、`beta`、`kl_coef`、`kl_target`、`dynamic_retries` | 沿用原生随机种子、更新数、保存间隔、学习率、偏好温度和策略控制 |
| `--agent-audit`、`--agent-delta-samples` | 打开逐步证据。0 表示全量参数比较，正式 GPU 配方为每个参数张量至多 4096 个坐标 |
| `--agent-input-hashes`、`--agent-curriculum`、`--agent-token-mixture` | 绑定读取的输入、配置分级课程、按有效监督 token 调整混合份额 |
| RLVR 的 `--temperature`、`--agent-reward-config`、`--max-steps`、`--max-tool-calls`、`--max-retries` | 采样温度、可选过程分与 v2 运行限制 |

各阶段专用参数和门槛整合在两个配方的 `training` 中。单阶段命令见 [监督训练](04_SUPERVISION.md) 与 [RLVR](07_RLVR.md)。推理与正式泛化评测见 [09](09_EVALUATION.md)。正式 test 只应在模型选择与配置冻结之后另行运行。

```bash
python -m scripts.agent_eval "$DATA/agent/test.jsonl" --mode generalization \
  --source-dir "$FINAL_MODEL" --source-step "$FINAL_STEP" --device cuda \
  --sha256 "$FROZEN_TEST_SHA256" --report out/final-agent.json --trace out/final-agent-trace.jsonl
python -m scripts.agent_chat '查询杭州仓库的苹果库存' --mode business --show-trace \
  --source-dir "$FINAL_MODEL" --source-step "$FINAL_STEP" --device cuda
python -m scripts.agent_smoke --output-dir out/agent-smoke --timeout 300
```

`FROZEN_TEST_SHA256` 来自冻结时留存的 `manifest.json` 中 `files["agent/test.jsonl"]`。`FINAL_MODEL` 和 `FINAL_STEP` 指实际获准评测的模型路径和步数。不要将 test 报告回灌课程或调参。
