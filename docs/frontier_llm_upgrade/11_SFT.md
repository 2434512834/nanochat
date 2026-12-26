# 正式流程中的本地混合 SFT

## 修改前记录与验收计划

与 [MID 记录](10_MID_TRAINING.md) 共用 Git、环境、单卡基线及九类风险清单。
local_recipe.build 生成校验过的有限序列，chat_sft_offline 预检、chat_sft.replay 重放，
packer 与优化器提交后记录 sft_coverage、sft_exposures 和 sft_resume，终评单独绑定检查点。
原 training_cycle.validate 和 train_direct 仅接受固定正步数，launch_text 与 text_inventory
固定绑定对话 Parquet。接入时须防止阶段提前晋升、误用负检查点号、混合数据绕过持出检查、
配方更换、计数混淆或停止后伪造完成状态。

计划测试普通固定步数兼容性、有限轮次真实 CPU 和单卡更新、终评与元数据、
重复调用、持出隔离、配方漂移、难度配额、文档覆盖和监督下限。
保留原优化器、精度、默认训练计划和所有评测门禁，不执行分布式验证。

## 接入合同

`launch_text --sft-local-recipe` 与 `formal_plan --sft-local-recipe` 通过 `scripts.sft_cycle`
把指定的 `local-sft-v1` 冻结文件绑定至 V2 的 SFT 阶段。原对话入口仍走正步数。
混合阶段以 `steps=-1` 对应 `--num-iterations=-1`，不接受额外 `--sft-steps` 或
`--stage-budgets` 中的 SFT 定额。启动器的预算摘要把更新数记为空，另报一轮样本和有效监督目标。
禁止把 -1 当作检查点步号或估算负 Token 数。

`training_cycle.validate` 核验容量、配方摘要、独立输入、关闭 ChatCORE 和 RL 持出验证。
`text_inventory.bind_view` 保留该配方路径，现有正式启动器仍要求检查 BASE 和 dialogue 的 Parquet 视图。
原始用户轮次、父样本和语义簇经 `pipeline_audit.audit_stage_splits` 与原生训练源及验证集共同检查，
训练和验证问题哈希均加入严格评测排除清单。自我改进产生的新数据也要复核。
在训练 BASE 前用当前 tokenizer 完整重放计划。`chat_sft` 入场时再次校验。
精确匹配仍无法排除未标注的语义近重复。

| 维度 | 配方与实现 |
|---|---|
| 来源和任务 | `sources` 支持 `lccc`、`jsonl`、`reasoning`、`verifiable`。可用中文会话、通用指令、数学、逻辑、代码、工具、结构化回答、可验证任务和多轮数据 |
| 混合标签 | `field` 在 `source_id`、`domain`、`task`、`difficulty` 中选一，`weights` 对应整数配额。支持源默认或行级难度值，不凭空推断难度 |
| 有效监督 | `coverage.min_supervised_tokens` 为总下限，`supervised_shares` 和 `max_share_error` 约束所选标签的实际监督份额。目标不符会失败，不按输入长度冒充监督 |
| 覆盖与重复 | `min_document_fraction` 需要明确的 `document_id`。`caps` 限制样本、同内容及簇曝光，`repeat_limits` 支持四个标签维度 |
| 实际输入 | 冻结计划按独立样本估算输入，检查点 `sft_exposures.local_distribution` 按真实装箱与移位计数。工具执行结果与用户输入不计入有效监督 |

原协议支持助手消息内的 `python`、`python_output` 和 `text` 部件。未新增通用外部工具协议。
`offline_mixture.freeze_next` 仍仅用于按域离线估计下一版配比。切换配方需新计划，不改变当前轮次。
可同时约束多项上限，但四个标签不支持同时指定任意联合分布。

## 启动、恢复与回滚

```bash
python -m nanochat.local_recipe "$MIX_SPEC" "$FROZEN" --max-seq-len 4096
python -m scripts.formal_plan --mid-budget "$MID_BUDGET" --sft-local-recipe "$FROZEN" --output "$NEW_PLAN"
python -m scripts.launch_text a800 --no-teacher --mid-budget "$MID_BUDGET" --sft-local-recipe "$FROZEN" --dry-run
python -m scripts.launch_text a800 --no-teacher --mid-budget "$MID_BUDGET" --sft-local-recipe "$FROZEN" --check
```

`MIX_SPEC` 指向本地样本配方，`FROZEN` 为未存在的新文件，冻结所用 tokenizer 须与实际 V2 计划一致。
`NEW_PLAN` 是新建计划检查文件。生产启动和原计划续跑使用 [生命周期](09_PRETRAINING.md) 的
`start_cycle` 与 `resume_cycle`，二者均会训练，需在正式批准后执行。
`train_direct` 从最后有效检查点恢复，继承已批准父模型 ID。
当且仅当检查点步号、父代、配方、数据指纹、已提交样本与有效目标数一致，
无拒收且独立终评与该 ID 匹配时，返回真实更新步号给 `promote`。随后仍需原有能力与质量门禁。
中途停止、早停未耗尽样本或缺完整终评时不得晋升。再次进入已完成的阶段不会重复更新。
回滚执行 `inspect_parent` 核实旧候选，停止使用失败的 SFT 分支。改配方时更换输出目录并重新走全链计划。

## 证据与限制

**PASS WITH LIMITATIONS**。第二轮 CPU 组合共 42 项通过、1 项跳过，用时 19.30 秒。
`test_local_sft_resume_cpu` 在第一个已提交检查点写完后中断子进程，重新进入正式训练调度，
跑到真实第 4 步，核对优化器、参数变更、样本与有效监督量、终评和幂等重入。
这组检查未逐位比较两次完整轨迹。`test_nine_sft_tasks_and_tool_masks` 验证构造的九类数据可编码，
工具输出为非监督区域，早期用户轮次与持出问题相同时拒绝。

定向用例见 `tests/test_frontier_mid_sft.py`。首轮单卡 `test_local_sft_cycle_cuda` 真正进入
`training_cycle.train_direct → scripts.chat_sft`，微型 FP32 模型、SDPA、单卡上下文 128，
4 次更新后检查参数改变、优化器存在、实际提交量及重复调用。记录用时 10.84 秒，
峰值 allocated 65.40 MiB、reserved 68.00 MiB，验证 BPB 8.0131。
这一结果仅用于流程核验。不得据此推断 D32 吞吐或中文质量。末轮回归见 [本轮记录](../../实验报告/专项测试/23_REGRESSION_RESULTS.md)。
正式 4K 混合数据、D32、BF16、分布式、跨进程 CUDA 逐位一致、所有九类真实数据的完整晋升及性能收益仍未验证。
