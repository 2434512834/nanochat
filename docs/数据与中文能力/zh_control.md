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

## 数据契约与消融

保留原生 SFT 消息格式。首个用户消息开头写 `精简等级 0`、`精简等级 1`、
`精简等级 2` 或 `精简等级 3`，数字后用中文句号、逗号、冒号、空白或左括号分隔。
前置 system 文本、历史回答、后续用户消息和样本标签均不参与解析。当前一段对话共享一个条件。
其他样本保持无注入。语气、风格、情绪、正式程度及保留约束继续采用自然语言指令。

| 档位 | 名称 | 示例目标 |
|---|---|---|
| 0 | Normal 正常 | 奶奶最爱吃自家院子里种的甜葡萄。 |
| 1 | Concise 简洁 | 奶奶最爱吃自家种的甜葡萄。 |
| 2 | Refined 精炼 | 奶奶最爱吃甜葡萄。 |
| 3 | Minimal 极简 | 奶奶最爱吃葡萄。 |

四档增加 `4 × n_embd` 个 FP32 参数。列对应档位，宽度维支持现有 AdamW 分片。
初始全零，正常档与关闭是两种操作。训练按文档 ID 将条件对齐到输入 token，
包含同一 prompt 和 assistant 的前向位置。推理按请求显式指定档位。两者均在
词嵌入与可选 n-gram 相加后、归一化与 Smear 之前叠加。条件由请求给定，
不能用目标答案长度、正确性或改写内容推导。

同一份冻结配方、父检查点、种子、批次、优化器策略及指令，应对照以下三组。

| 组别 | 训练 | 生成 |
|---|---|---|
| 原生基线 | 关闭 | 仅文字指令 |
| 条件训练 | 开启 | 同一文字指令与匹配的条件 |
| 推理消融 | 复用条件训练权重 | 仅文字指令，省略条件参数 |

不要将归档适配器的权重加载到此表，也不要将旧版删减规则的示例直接混入新四档对照。

## WSL 入口

以下仅列待执行示例。将路径和上下文换成对应的冻结配方与有效父模型。
`$RECIPE` 指向 `nanochat.local_recipe` 生成的 local-sft-v1 文件，
`$CONTEXT` 等于配方的 capacity 减一。为各训练组准备独立输出目录。

```bash
python -m scripts.launch_text a800 --plan --no-teacher \
  --sft-local-recipe "$RECIPE" --conditional-embedding
python -m scripts.formal_plan --sft-local-recipe "$RECIPE" --conditional-embedding \
  --output "$NEW_PLAN"
```

两个入口仅向 SFT 阶段传递开关。默认实验目录增加 `-conditional` 后缀，
显式指定目录仍由调用者管理。只生成计划不读取原始数据。正式数据预检及实际 SFT
读取选中样本，缺少任何可识别的精简指令时拒绝训练。升阶还要求已提交条件样本的
有效监督 token 为正且各档总数与实际提交总数一致。

单独运行原生 SFT 时，以下参数可追加到已选定父模型、批次及保存策略的启动命令。
基线只去掉最后一个参数。新增参数时不加载旧 BASE 优化器缓冲。

```bash
--sft-sampling-recipe="$RECIPE" --max-seq-len="$CONTEXT" --num-iterations=-1 \
--chatcore-every=-1 --isolate-conversations=1 --reset-conversation-positions=1 \
--load-optimizer=0 --conditional-embedding
```

未开启时，模型规范化配置不写此默认字段，旧检查点沿用原有摘要和参数名。
受控 SFT 检查点保存权重、优化器及 `sft_resume.config.control_policy`，
后者绑定提取策略版本和各 split 按逻辑顺序排列的条件摘要。
`sft_exposures.control_supervised_tokens` 记录各档和无条件样本的有效监督量。
续训沿用其余训练设置，以 `--resume-step` 替换 `--model-step`，自动继承控制模块；
显式切换架构会被拒绝。后续无条件 stage_train 和 chat_rl 保留并冻结该表。

```bash
python -m scripts.chat_cli --source=sft --model-tag="$TAG" --control-level=2 \
  --prompt='精简等级 2。请保留人物、动作与对象。奶奶最爱吃自家院子里种的甜葡萄。'
```

Python 调用可将 `nanochat.control.control_level_for(conversation)` 返回的
0 至 3 或 None 传给 `Engine.generate_steps`、`Engine.generate_batch`、
`GPT.generate` 或 `GPT.forward` 的 `control_level`。每个分块和增量调用必须沿用
相同参数。需要切换时重建或重置 KV，重新预填充。Engine 前缀缓存按作用域及档位分离。
受控推理支持原生文本请求、分块预填充和同一提示的多候选复制。图像、推测解码、
外部 Qwen 引擎和 CLI 算术重试不接受该参数。连续批处理、分页 KV、候选重排和其他
服务端入口未接条件参数，应按无注入运行，不能计入受控组。

## 验收状态

`tests/test_conditional_embedding.py` 准备了 8 个测试函数，其中 SFT 进程级中断恢复用
`NANOCHAT_RUN_SFT_TRAJECTORY=1` 显式启用。在 WSL Linux 中待执行的定向入口为
`NANOCHAT_RUN_SFT_TRAJECTORY=1 python -m pytest tests/test_conditional_embedding.py`。
本轮执行 0 项。功能、梯度、参数更新、数值、优化器、RNG、断点恢复、GPU 性能、
事实保真及模型能力均为 NOT VERIFIED。正式验收状态为 BLOCKED，待后续验证。
