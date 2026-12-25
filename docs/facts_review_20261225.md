# 评测、训练与事实绑定复核

## 修改前记录

本地 main 为 3d4f8b605137a8d5b94e017465a5d41ee3aaaa11。保留未提交的上轮 5 个 Python 文件、4 份文档、独立 D32 验收修改和全部未跟踪产物。在已运行的 Ubuntu 云端 HOME 新目录分别保存基线、候选与记录。现有环境 Python 3.11.10、PyTorch 2.9.1+cu128、单 A800，其他作业在使用显存。不得启动正式训练。遵守 docs/regression-audit-policy.md。

|路径与基线|风险、修复假设和计划|
|---|---|
|data/capability_tasks.generate_split → write_dataset → verifiable_tasks.load_split → chat_sft / fixed_eval。1000 组 dev 原规则 6000/6000，历史置换后 2691/6000|新版本解耦标签、实体与位置。检查语义重建、固定规则、成对事实、训练隔离、种子与完整回合。旧结果不覆盖，不以新题分数冒充旧题提升|
|scripts/prepare_formal_data.mid_rows → prepare。63 至 65、127 至 129、192 篇产出 0、0、1、1、1、2、2 组|排他上界丢满组。核对空集、重复、余数、分区与逐篇顺序，不向已有产物写入|
|scripts/base_train → Muon → checkpoint。旧报告第 3 步二阶矩分歧，新主干严格模式已限定优化器 eager|复核现有 4 对 2+2 测试及已保存的 CUDA 观测，禁改容差。核查全仓依赖、CUDA 流、数值、梯度、采样、缓存、恢复、数据、分布式和性能|
|nanochat/local_recipe.build → _plan → replay → SFT。旧校准 896 降至 807 样本|保留现有多来源入口与预算，新增可选样本与文档覆盖下界及有效份额容差。风险为不可行配额、伪文档或重放漂移。比较实际确定性序列、上限、冲突与提交口径|
|training_routes.pipeline_audit → SplitGuard → 奖励头。原先仅精确摘要|检查显式语义簇交叉和角色边界。未提供内容的导入摘要不能宣称完成语义比对。验证父权重、预算和零信号拒绝|
|独立短文本实验、scripts/dsa_copy_probe 与真实选择器|固定题、种子和配对变量，记录反事实、无关扰动、插值和外推。未过短题不扩长训练。D32 只读容量预检，不启动正式训练或扩大 RLVR|
