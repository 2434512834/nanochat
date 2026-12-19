# 中期训练、推理冷启动与迭代训练

在 WSL Linux 的项目根目录运行。JSON 文件是训练模板，需将路径、步数、设备及数据替换为当前实验的实际值。全部命令都使用项目虚拟环境。

## 完整训练或从已有权重启动

```bash
.venv/bin/python -m scripts.stage_pipeline runs/reasoning_cycle.json
```

版本 2 流程依次训练分词器、Base、七段 CPT、SFT、推理冷启动和 RLVR。它在当前运行目录展开 mid_training，使用刚晋级的 Base，忽略中训模板的独立 source 和 run_dir。全局评测由版本 2 的 evaluations 和 capabilities_file 指定。每段写入决策和最新晋级指针，best.json 对应已晋级模型中开发集均分最高的模型。数据准备失败、训练异常或硬性门槛未通过时，后续阶段停止，旧权重保留。

仅中训时先预览，然后用同一配置执行。

```bash
.venv/bin/python -m scripts.mid_train runs/mid_training.json
.venv/bin/python -m scripts.mid_train runs/mid_training.json --execute
```

- 模板假定源模型支持 2048 Token。知识关联、数学、代码、逻辑、复杂指令、长程和融合依次运行。长程阶段把上下文扩到 4096，训练和验证都需要能覆盖目标长度的样本。若源模型已支持此长度，移除 extend。
- 每行 CPT 数据使用 `{"text":"完整文档"}`。每段设置独立的 lr、steps、context、validation 和 weights。train、replay 和 tasks 权重为相对采样权重。验证集与回放验证集均不得用于训练。
- ce 使用下一 Token 预测。fim 按 fim_rate 随机改为中间片段补全。kd 需要 teacher 对象包含 dir 和 step，可设置 soft_weight。模板中多个专项使用同一目标，通过数据和混合比例区分。
- 两个损失门槛比较阶段训练前后的变化。可添加固定 dev_gate 或 capabilities。独立运行的 promoted.json 只指向通过所有门槛的最近阶段。保持运行目录和配置不变可复用已验证的阶段和已保存断点。

已有 SFT 时可独立执行冷启动。

```bash
.venv/bin/python -m scripts.cold_start --source-dir checkpoints/sft --source-step 500 --run-dir out/cold
```

编辑 runs/cold_start.stage.json 指定训练和验证数据。每行包含可信参考答案、独立检查规则和待训练示范。process 逐行检查全部步骤，每个位置可以给出多个允许值。示范的正文 Token 数不得超过 budget。技能标签为 decompose、calculate、check、verify、plan、correct、budget、direct，分别表示分解、计算、约束检查、验证、计划、纠错、预算控制和直接回答。标签用于数据准入，实际能力依赖示范内容。可通过 --task 和 --sampling-schedule 为不同技能文件分配采样权重。

```json
{"prompt":"每箱3件，共4箱。再取走2件，还剩多少？","skill":"calculate","budget":96,"teacher":"reviewed","response":"3×4=12\n12-2=10","answer":"3×4=12\n12-2=10","verifier":"process","environment":{"steps":[["3×4=12"],["12-2=10"]]}}
```

## 推理与评测

```bash
.venv/bin/python -m scripts.reasoning_search --source-dir out/cold/model --source-step 100 --prompt '17*19' --budget 128
.venv/bin/python -m scripts.reasoning_search --source-dir out/cold/model --source-step 100 --dev data/repair/dev.jsonl --budget 768 --candidates 4 --refinements 1
```

默认按文本长度、关键词和算术模式估计难度，也可以指定 0 到 1 的 difficulty。简单题限制首答长度，中等题单次生成，困难题使用多候选和草稿修正。总预算包括失败尝试和终止 Token，不包括输入和预填充。采样使用 Engine 的 KV 缓存，禁用工具执行，未生成结束符的回复会被丢弃。

题面能独立求解的整数算术会进行确定性验证，验证通过后允许提前返回，否则可拒答。其他题按候选最后一行的规范化文本投票，同票时优先修订稿，再选较短答案。投票无法证明正确性。评测报告给出整体及分领域准确率、生成 Token 和尝试次数。可在同一开发集比较不同预算。

## 自动迭代

```bash
.venv/bin/python -m scripts.self_improve runs/self_improve.json
```

每次运行需使用新目录。训练、验证、开发三个文件必填，可额外配置 test 文件。每个文件均为 JSONL，split 如有提供必须匹配 train、validation、dev 或 test。示例如下。

```json
{"prompt":"17*19","answer":"323","verifier":"exact","domain":"math","difficulty":0.7,"family_id":"mul-17-19"}
```

- 单轮任务支持 exact、math、process、logic 和 code。仅使用可信任务和验证环境。exact 适合唯一文本答案。过程题应使用 process 显式列出可接受步骤。代码验证依赖项目现有沙箱。
- 在生成前检查规范化问题与 family_id、group_id、sample_id、parent_id 的跨集重叠。改写题需标同一来源 ID。程序无法仅凭文本保证语义不重叠，也无法追溯未提供的预训练数据。
- 只修复训练集首答失败的问题。候选须经外部参考或规则验证。可配置独立 teacher 的 dir 和 step，要求教师也至少生成一个通过验证的候选。按领域和难度轮流取样，每题最多一条。max_repairs 可限制每轮样本数。
- validation 只做损失门槛，dev 只做晋级和停止判断。总体准确率须严格提高且每个领域均不得下降。可选 test 仅在循环结束后对最佳模型评分一次，启动时会读取并检查格式及重叠。
- 达到轮数上限、开发集全对、无有效修正或达到 patience 时停止。查看各轮 mining.json、decision.json 和根目录 best.json、result.json。若训练异常，保留 best.json，排查后可将其中 source 作为新运行的起点。
