# 四档精简条件注入

## 修改前记录

基线为本地 main 的 `ce3656fa8eedbbd4c56006c91279eadbd35d64ea`。工作区已有未提交实验、
脚本和测试，包括 `scripts/chat_sft.py`、`scripts/training_cli.py`、`eval/loss_eval.py`。
保留现有修改与产物。项目依赖声明为 Python >=3.10、PyTorch 2.9.1，运行环境按仓库规范选 WSL Linux。

现有 `experiments/text_skills/control` 在冻结的 GPT 末端隐藏状态上运行独立适配器，
带动作、状态和语气等实验目标。原生 SFT 仅传文本和监督标签，未传精简条件。
本次目标是在原生 GPT 上对比相同指令有、无输入条件向量的效果，归档权重和接口保持独立。
条件是否改善事实保真与档位区分仍属假设。

预计涉及 `nanochat/{control,model_config,gpt,model_stats,engine,runtime_consistency}.py`、
`scripts/{training_cli,chat_sft,chat_cli}.py`、`eval/loss_eval.py`、
`tests/test_conditional_embedding.py` 和本文。调用链如下。

1. SFT 数据源经 ConversationPacker 生成逻辑样本索引和文档 ID。训练和 SFT 留出集使用
   同一规则提取首个用户指令，按输入位置对齐。标签、Loss Mask 和分区权重保持原语义。
2. GPT 输入嵌入叠加可选条件，随后沿用原有归一化、Smear、Attention、LM Head、
   AdamW 嵌入组及 checkpoint 保存和严格加载。
3. Chat CLI 和 Engine 经请求级参数进入 GPT 完整前向、分块预填充与逐字解码，
   复用 KV 之前核对控制条件。

高风险包括跨文档条件串扰、助手答案泄漏、旧模型配置摘要变化、恢复时优化器分组错位、
空监督 rank 缺梯度和前缀复用串档。另需关注 H2D 生命周期、混合精度、增量解码边界和性能。
计划覆盖参数边界、关闭等价、打包隔离、梯度和参数更新、哈希和 checkpoint 严格恢复、
单步及多候选 KV 一致性、实际 SFT 中断重启。后续另需在目标设备进行混合精度、
多 rank、CUDA Graph、连续批处理及相同输入吞吐和显存对照。按本轮范围暂不运行。

追加正式入口范围。工作区内 `scripts/launch_text.py`、`scripts/formal_plan.py`、
`scripts/training_cycle.py` 有未提交修改，`scripts/sft_cycle.py` 为已有未跟踪文件。
当前两个启动器经 `sft_cycle.bind` 替换对话数据，`training_cycle.train_direct` 统一指定
首训 `--load-optimizer 0`，最后由 `sft_cycle.complete` 判断能否升阶。计划沿此链路
传递开关、检查数据和控制条件绑定，防止旧实验目录误用及无控制样本时误报成功。
验收补充正式计划传参、上游无配方拒绝、控制条件不一致拒绝升阶。

另经 `scripts/stage_train.py` 和 `scripts/chat_rl.py` 追踪后续无条件目标。
前者有原有未提交改动。两个入口均不传精简等级。受控检查点新增参数在该路径无梯度，
可能触发 StageGroup 或 MuonAdamW 的缺梯度检查。计划在两个入口创建优化器前冻结
该表，并覆盖冻结时的参数分组。原有缺梯度门禁保持不变。
