# 平台边界与保留清单

按调用关系审查。表中路径相对仓库根目录，花括号列出同职责文件。未确认独立服务端、管理界面、第三方业务网关、常驻任务编排或多租户功能。F 类独立应用和 G 类确认废弃的文件均为 0，删除 0。没有迁移或删除模型、数据和实验目录。

| 文件 | 是否属于平台 | 是否训练依赖 | 保留或删除 | 原因 |
|---|---|---|---|---|
|scripts/{agent_train,stage_train,rlvr_train}.py、nanochat/agent/train.py|否|是|保留|A 专项入口与共享更新循环|
|nanochat/training_routes/{agent_examples,agent_curriculum,policy,joint}.py|否|是|保留|A 编码、晋级、梯度与多域控制|
|nanochat/rollout/{__init__,service}.py|否|是|保留|A 进程内采样及策略快照，Joint 调用|
|nanochat/agent/pipeline.py、scripts/agent_pipeline.py、runs/agent*.json|否|可选|保留|A 本地分阶段训练命令和数据绑定|
|data/agent_zh/{__init__,generation,scenes,distill,publish,views}.py、scripts/agent_data.py|否|是|保留|B 分区、轨迹、偏好和教师数据|
|nanochat/agent/{trajectories,protocol}.py|否|是|保留|B 轨迹校验、消息和动作契约|
|nanochat/agent/{session,runtime,simulation,tools,snapshot}.py|否|是|保留|C 交互状态与受限工具执行|
|nanochat/agent/{database,repository,offline_search,sandbox}.py|否|按任务|保留|C 本地任务环境及隔离边界|
|nanochat/agent/behavior.py、nanochat/rewards/*.py|否|是|保留|D 验证、奖励和共享任务评分|
|nanochat/agent/evaluation.py、scripts/agent_eval.py、eval/agent_retention_dev.jsonl|否|评测|保留|D 分模式计分和回归探针|
|nanochat/agent/{__init__,__main__,inference,json_decoding}.py、scripts/agent_chat.py|否|按模式|保留|E 包接口、命令行诊断及约束解码|
|scripts/agent_{micro,resume_check,reward_check,smoke}.py、tests/test_agent*.py|否|测试|保留|E 微训、精确性及兼容性检查|

没有删除操作需要恢复。普通聊天入口与训练环境相互独立。测试覆盖 test_service、test_joint_resume、test_agent_pipeline_plan_and_pin 和离线评测。
