# 工具调用与 Agent 训练

**PARTIAL**。静态审查覆盖能力 66 至 80。单机工具环境、仓库快照、受限执行器及动作训练已有入口。本轮未执行沙箱、外部工具或 Agent 训练。未验证隔离前，所有代码、SQL 与仓库构建任务为 **BLOCKED**。拒绝以宿主进程替代。

## 真实路径与缺口

| 路径 | 实际行为 | 准入检查 |
|---|---|---|
| Tokenizer、SFT、聊天推理 | `nanochat.chat_protocol.render_supervised_conversation` 把 assistant 的 python 片段标为 tool_call，紧随的 python_output 正文和边界不监督。`assistant_response.AssistantResponseParser` 按顺序校验 call_id 并记录来源 | 逐 token 回放原始输出、助手动作、外部结果和终止标记。乱序或重复结果必须拒绝。不能据此认定任意 JSON Schema 或并行工具调用已经支持 |
| 交互训练 | `nanochat.agent.train → nanochat.agent.train → scripts.stage_train` 使用 RLVR、mixed 验证、要求交互环境或 agent_steps。`nanochat.rollout.sample_group` 调用模型生成，在 `Session.step` 返回观察后通过 `render_next_turn` 继续。标签只保留采样回复及终止符，其余位置为 -100 | 逐位比较 action token 与有效标签。观察含诱导文本、截断、特殊标记及失败时仍不能成为策略目标。全部奖励相同不可虚报更新 |
| 可验证任务 | `nanochat.agent.session.Session` 管理工作区、预算、工具白名单与终态。一次处理一个动作。支持受限文件修改、文档检索、表格、只读查询和仓库工具。修改会撤销先前构建通过状态 | 反馈 ok 只能说明调用完成。必须验 finish、目标文件、必要工具、已访问证据、隐藏判定。拒绝错误路径、伪造引用、越权、超步和超长返回 |
| 轨迹复用与评测 | `scripts.kd_generate → nanochat.agent.trajectories.verified_episode` 完整验证后再保留动作。`python -m nanochat.agent` 分 replay 和模型推理，保留近期完整交互 | 回放测环境可解性。模型推理只能看题面和允许的反馈。脚本式步骤匹配、交互终态、独立公开榜单分别统计 |

当前聊天工具事件与 Agent JSON 动作属于两套协议。没有核实统一的跨轮全局调用 ID、并发结果归并、通用模式校验、跨进程任务状态恢复及多 Agent 权限隔离。文档检索使用任务内语料。虚拟文件、受限数据库与沙箱不能外推到真实联网研究、任意机器操作或长期自主任务。

## 隔离与未来单卡验收

仅在已批准的 Linux 环境审核 bubblewrap、prlimit、用户命名空间、只读依赖、网络隔离、临时目录、资源上限及宿主不可见性。先用受控无害夹具验证拒绝路径。`nanochat.agent.sandbox.check_runtime` 只验证最小进程可启动，不能证明所有隔离边界。仓库构建还需单独审核快照摘要、可修改范围、依赖包与独立隐藏判定。隐藏命令和候选代码共处沙箱时，作弊抗性仍需外部验证。禁止向模型暴露密钥、验证答案或私有提交。

```bash
python -m pytest -q tests/test_chat_protocol.py tests/test_agent_environments.py \
    tests/test_repository_task.py tests/test_verified_bonus_only.py
python -m nanochat.agent "$AGENT_DEV" --replay --report "$RUN/reference.json"
python -m nanochat.agent "$AGENT_DEV" --source-dir "$MODEL" --source-step "$STEP" \
    --device cuda --report "$RUN/model.json"
job=(python -m nanochat.agent.train --source-dir "$MODEL" --source-step "$STEP" \
    --output-dir "$RUN/policy" --train "$AGENT_TRAIN" --validation "$AGENT_VAL" \
    --device cuda --steps "$N" --save-every "$SAVE" --group-size "$GROUP" \
    --reply-budget "$REPLY" --episode-budget "$EPISODE" --joint-policy)
"${job[@]}"
```

仅含经审核参考动作的样例可回放。上面最后一行是未来获准训练入口。恢复时用 `"${job[@]}" --resume-step "$K"` 替换最后一行，K 为已提交且早于 N 的更新。流水线示例 `runs/project_agent.json` 还依赖真实任务文件。勿把样例门槛当作生产承诺。

## 证据及回滚

历史 [生命周期审计](../llm_training_audit/03_LIFECYCLE.md) 记录 Agent 实跑缺乏有效策略更新。[事实复核](../审计/facts_review_20261225.md) 曾记录隔离环境缺失，需在每台目标机重新检查。测试 `test_rlvr_feedback_and_mask` 比较动作与标签，`test_agent_training_step` 使用替身生成器证明训练路径可更新，不能据此报告自主任务成功率。

准入要求越权成功、隐藏信息泄漏、观察标签及无奖励差异下的伪更新均为零。按任务报告终态成功率、失败后恢复、动作数、成本、截断、非法调用和环境故障。对训练恢复比较相同种子下的环境版本、任务顺序、采样、奖励、参数和优化器状态。更新边界恢复不等同于重启一半的在线任务。未知外部副作用不能自动重放。失败立即停止该候选，保留隔离日志与未应用补丁，恢复父检查点和原工具许可集。
