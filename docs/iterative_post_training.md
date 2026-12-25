# 中文后训练与自动迭代

## 从已有模型生成中文 RFT 计划

在 WSL 的仓库目录中，以下命令用于后续实际运行。导出目录须为新目录。按实际路径和步数指定已训练的模型。

```bash
python -m scripts.dialogue_zh --source-dir outputs/chatsft_checkpoints/stage3 --source-step 100 --output outputs/dialogue-rounds --device cuda
python -m scripts.self_improve outputs/dialogue-rounds/rft.json
```

选择 `iterative.json` 可以每轮先执行 RFT，再执行 DPO。两个计划独立使用原始源模型。导出还保留原有 `pipeline.json`，以及用于训练和选择奖励头、在线采样和偏好验证的独立文件。多轮历史保留到最后一条用户消息。

中文小样本默认按参考答案精确判定。开发集前三条用于阶段验证，其余用于晋级，测试集不用于选择模型。开放回答的同义改写可能被精确判定拒绝，写作与开放域任务建议使用独立教师。没有合格样本时会记录原因并保留父模型。

## 通用自我改进

`scripts.self_improve` 原有可验证任务模式继续可用。使用 `"strategy": "general"` 时，配置包含源模型 `source`、新目录 `run_dir`、训练文件 `train`、阶段验证文件 `validation`、晋级文件 `dev`、轮数 `rounds` 和每阶段更新数 `steps`。也可作为 V2 的 `self_improve` 配置，由编排器提供源模型和工作目录。可选 `test` 只用于最终报告，严格训练计划继续禁止使用测试集。

- `actions` 支持 `["rft"]`、`["dpo"]`、`["rft","dpo"]`。一次生成同时产生两类数据。若某个必选阶段没有可用数据，整轮不训练。RFT 复用 distill 的交叉熵路径，只监督新生成的最后一条回复。
- 每行 JSON 需要 `prompt` 文本或对话数组、`answer` 或 `chosen`，可加 `domain`、`group_id` 等来源标识。执行 DPO 时 validation 另需 `rejected`。任意拆分间的用户问题和会话身份必须隔离。
- `verifier` 可使用仓库已注册的 `exact`、`instruction`、`math`、`logic`、`code`、`zh_rubric` 等及相应的可信 `environment`。独立教师评分使用 `"verifier":"judge"` 和非空 `rubric`，并在 `mine.judge` 指定独立检查点的 `dir`、`step`、`checkpoint_id`。候选模型只接收原问题。
- `mine` 默认每题生成 6 次，第一次为贪心，后续温度 0.85，最多 256 个新 token。设置 `failures_only` 为 true 可只修正首次失败的题。截断和空输出不进入偏好对。教师将“对”和“错”两个完整标签的序列分数归一化，默认至少 0.8 为正例、至多 0.2 为负例。该分数未经校准。确定性验证器只取满分和零分作为偏好对。
- 每轮记录各领域首答失败数、保留数量、阶段清单及决策。只有阶段门槛全部满足、独立开发集贪心准确率严格提升、各领域均未下降且外层晋级检查通过，才会更新 `best.json`。失败仍从上一次晋级模型开始，连续失败达到 `patience` 即停止。单独运行要求新目录。

## 普通 V2 循环

在已有 V2 计划顶层增加以下字段即可。原始 `stages` 仍须遵守原来的顺序。循环段允许按业务顺序重复 SFT、蒸馏、DPO、RLVR、joint 和 agent。每段的父模型均为上一次成功晋级的模型。普通 V2 使用 `scripts.stage_pipeline`，固定窗口和托管训练的预算清单不自动扩展。

```json
{
  "post_training_loop": {
    "rounds": 2,
    "stages": [
      {
        "mode": "distill", "steps": 20, "optional": true,
        "mine": {"device": "cuda", "candidates": 6, "max_tokens": 128},
        "args": ["--device=cuda", "--train=data/rft/train.jsonl", "--validation=data/rft/validation.jsonl"],
        "gates": [{"split": "validation", "metric": "loss", "op": "max_increase", "value": 0}]
      },
      {
        "mode": "dpo", "steps": 10, "optional": true,
        "mine": {"device": "cuda", "candidates": 8},
        "args": ["--device=cuda", "--train=data/rft/train.jsonl", "--validation=data/rft/validation.jsonl"],
        "gates": [{"split": "validation", "metric": "preference_win_rate", "op": "min", "value": 0.6}]
      },
      {
        "mode": "rlvr", "steps": 10,
        "args": ["--device=cuda", "--train=data/rlvr/train.jsonl", "--validation=data/rlvr/dev.jsonl", "--verifier=mixed"],
        "gates": [{"split": "validation", "metric": "verified_accuracy", "op": "min", "value": 0.25}]
      }
    ]
  }
}
```

带 `mine` 的每个阶段从当时的父模型重新采样。原始输入按通用自我改进格式提供。编排器在 `mined-序号` 中原子发布筛选结果并绑定来源、检查点和文件 SHA256。恢复时复用已有样本。普通 SFT 使用独立的初始化标签与输出标签，仍按原有规则绑定父检查点并重建优化器。

## 偏好与策略训练

正式 DPO 计划要求严格胜率至少 60%、平局率不超过 20%、非平局至少 3 对。加权准确率仍可报告。缺少新指标的旧结果不能直接据此晋级。V2 还执行全局开发集和配置中的分领域退化检查。独立 V1 计划可通过 `dev_gate` 指定能力评测。

- 多轮 Online DPO 使用完整 `prompt` 和 `--online-reward`。V2 可通过 `reward` 绑定由当前父模型训练的 pair 或 outcome 奖励头。验证问题必须与奖励头数据分离。
- 工具轨迹 DPO 使用相同的用户历史，两条分支 `chosen` 和 `rejected` 分别给出从 assistant 开始和结束的消息数组。工具观察参与上下文，损失只覆盖分支中的助手动作。
- `--preference=kto` 使用 `{"prompt":"问题","response":"回答","desirable":true}` 或 false 训练，独立验证仍用偏好对。参考点采用观测回答前缀上的逐 token 条件 KL 求和并停止梯度。这是对序列 KL 的近似。参见 [KTO](https://arxiv.org/abs/2402.01306)。
- `--preference=orpo` 复用偏好对，将 chosen 平均负对数似然与对数赔率损失相加，用 `--beta` 控制赔率项权重，无需加载冻结参考模型。参见 [ORPO](https://arxiv.org/abs/2403.07691)。
- [SDPO、SDFT、教师路由与跨分词器蒸馏](conditional_distillation.md) 和 [GSPO、DAPO 与 PPO](rlvr_policy_algorithms.md) 分别沿用 distill 和 RLVR 入口。

## A800 六小时窗口

`runs/a800_6h_formal.json` 默认在 SFT 后执行 DPO、RLVR，随后独立评测、推理和候选选择。开始前需备齐配置引用的训练集、验证集及 `artifacts/dev-cases.jsonl`。评测数据哈希留空时在窗口开始时固定，显式值必须匹配。只需要前半段时可用 `--end sft`。专项 SFT、教师蒸馏和 Agent 训练仍需单独配置。没有修改六小时预算、分词器或模型结构，实际是否能在预算内完成尚未测量。
