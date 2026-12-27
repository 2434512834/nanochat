# 数据与防泄漏

zh-v3 是可选模板版本，默认 zh-v2 保持原有分布。数据容器仍为 agent-zh-v2，环境为 sim-v2。seed 42 的 240 条场景已执行 generate 和 check。

|视图|训练|开发|测试|
|---|---:|---:|---:|
|环境、参考动作和验证目标|180|30|30|
|SFT|180|30|无|
|规则 KD|180|30|无|
|局部动作偏好|468|80|无|

冻结测试文件 SHA256 为 `dac2ef9faf9f2e4fa2f3cefcea6e3d4de101be1f69af71ffb70c93259ca32860`。该值仅适用于本次输入和版本。

新增 renamed、empty、partial、reconcile、handoff、long_context。它们覆盖参数改名、空表、部分成功、求和、订单到库存再到计算器、对话改写与干扰。原有反事实、权限、错误恢复、工具别名和组合留出继续保留。0–9 为训练难度索引，9 级训练数据与独立 OOD 测试仍分开。

agent_metadata 记录 task_id、sample_id、group_id、template_id、环境哈希、任务哈希、种子、难度、用途、步数和 token 预算。环境中的工具定义按协议解析，prompt 是用户可见请求，goal 和 answer 分别含私有终态和参考动作。教师只能看到本轮之前的历史。规则示范、KD、DPO 继承同一分组，DPO 另记来源样本和分叉位置。SplitAudit 检查跨分区来源与专用留出特征。验证器不负责修补模型输出。

本地随机 Qwen2 微型权重只验证了拒收路径。5 条 train/dev 尝试都未完成有效轨迹，ready=false。合格教师尚未完成生产验收。单目录 micro 独立使用 32/6/12 条合成样本，同模板、两个可能的文件名，仅用于工程检查。
