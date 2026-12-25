# Qwen4 离线文本蒸馏与步骤审核

使用学生原有分词器重新编码完整文本。离线入口不连接服务，也不加载教师权重。
本地回答文件由提供者负责确认来源。工具会核对模型标识、题号、原题和字节摘要，
无法独立证明回答来自某次真实推理。

## 输入和命令

在 WSL 的仓库根目录下准备两份 UTF-8 JSONL。以下是用于检查格式的虚构样例。
第一份 `prompts.jsonl` 由出题者提供。教师只看到 `prompt`，题目需自带所需格式与操作数含义。

```jsonl
{"sample_id":"a","split":"train","stage":"post_training","prompt":"计算3加4。用【推导】和【答案】分段，推导写一行 JSON，引用 fact:first 和 fact:second。","match":"steps","facts":{"first":3,"second":4},"goal":{"kind":"addition"},"answer":"7"}
{"sample_id":"b","split":"validation","stage":"sft","prompt":"把‘苹果属于水果’中的类别单独写出来。","match":"exact","answer":"水果"}
```

第二份 `responses.jsonl` 每行一条候选。回答要保留实际停止原因。每个问题至少有一条候选。

```jsonl
{"sample_id":"a","model":"qwen4-35b-a3b-compact","prompt":"计算3加4。用【推导】和【答案】分段，推导写一行 JSON，引用 fact:first 和 fact:second。","finish_reason":"stop","response":"【推导】\n{\"id\":\"s1\",\"op\":\"add\",\"inputs\":[\"fact:first\",\"fact:second\"],\"result\":6}\n【答案】\n7"}
{"sample_id":"a","model":"qwen4-35b-a3b-compact","prompt":"计算3加4。用【推导】和【答案】分段，推导写一行 JSON，引用 fact:first 和 fact:second。","finish_reason":"stop","response":"【推导】\n{\"id\":\"s1\",\"op\":\"add\",\"inputs\":[\"fact:first\",\"fact:second\"],\"result\":7}\n【答案】\n7"}
{"sample_id":"b","model":"qwen4-35b-a3b-compact","prompt":"把‘苹果属于水果’中的类别单独写出来。","finish_reason":"stop","response":"水果"}
```

```bash
python -m scripts.qwen4_teacher --prompts prompts.jsonl --responses responses.jsonl --output teacher-pack
python -m scripts.launch_text rtx --plan --qwen4-teacher teacher-pack
```

去掉 `--responses` 时沿用回环服务，每题请求一次。要做拒绝采样，提供离线多候选。
可用 `--server-id` 指定原入口支持的 Qwen4 模型别名。每个候选的 `model` 必须与其一致。
输出必须是新目录。根目录 `train.jsonl` 和 `validation.jsonl` 每题只取文件中首个完整且通过验证的候选。
两个集合都需有合格回答。题号、规范化问题、分组和已知推理任务的同组操作数均检查跨集重复。
改写或来自同一原题的变体仍需标注一致的 `group_id` 或 `parent_id`。

## 验证规则

- `match=exact` 按去除两端空白后的整段回答匹配。知识、改写等文本任务需要可信的完整参考答案。
- `match=steps` 采用仓库的可执行步骤验证器。先用 `facts` 和 `goal` 复算参考答案，
  再检查每步结果、引用关系、最终目标和可选校验。常规任务拒绝无法复核的自由文本拆解。
  出题者需自行确保自然语言题意和结构化事实一致。
- 支持 `addition` 的 `first,second`、`net_payment` 的
  `first_quantity,second_quantity,unit_price,discount`，以及 `arithmetic` 的 `a,b`。
  最后一种需要 `goal.operation` 和顶层 `arithmetic_arm`，沿用有符号算术 B 或 C 组的步骤定义。
  目标可附 `unit`。任意自然语言推理不适用这项检查。
- 旧版 v1 包继续按原规则复核。仅旧式无阶段的回环请求和旧包允许 `match=last_line`，
  这种样本没有过程监督。已有默认提示文件混有该模式，离线使用时需另备题库。

## 各训练入口

|数据目录|产生条件|消费者|
|---|---|---|
|包根目录|全部通过的文本|原有 `--qwen4-teacher` 或 `scripts.distill_train`|
|`cpt/`|显式 `stage=knowledge`|用 `scripts.cpt_train` 继续训练问答文档|
|`sft/`|显式 `stage=sft`|用 `scripts.distill_train` 读取 messages 示范，只监督回复|
|`process/`|合格的步骤题，含 `stage=post_training`|用 `scripts.reward_train --kind process` 训练独立步骤评分头|
|`correction/`|有已确认首个计算错误的配对|用 `scripts.distill_train` 对带定位提示的草稿学习重算|
|`dpo/`|同一问题的通过和计算错误候选|用 `scripts.chat_dpo` 读取偏好对|

各子目录依数据按需生成，使用相应入口的 `--train` 和 `--validation` 明确选择两份文件。
样例只演示根目录和派生数据格式，未给每个派生任务配齐两份数据。
过程评分头要求训练集同时含正负标签。负例只取此前步骤与通过答案逐行相同、
首错为计算错误的候选。过程标签在首错处以 0 结束，后续步骤不参与评分头训练。
缺少合格配对时不会生成虚构纠错或偏好对。

v2 包的 `audit.jsonl` 按题号和题内候选序号记录拒绝原因、可定位的首错和选择结果。
原始候选快照包含被拒回答，严禁直接用于正例训练。脚本发布前和正式训练计划复核时，
`scripts.qwen4_teacher.check_pack` 按输入快照重建选择及派生文件，核对字节、数量和清单。
直接使用其他训练入口前也应复核，并保留原包的清单和文件摘要。

定向验证命令为 `python -m pytest -q tests/test_teacher_targets.py tests/test_qwen4_teacher.py tests/test_arithmetic_verifier.py tests/test_reasoning_corpus.py tests/test_stage_input_integrity.py`。
