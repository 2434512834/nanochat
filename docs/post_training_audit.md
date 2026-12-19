# 训练阶段审计与单设备实验

## 当前入口

常规训练使用 scripts.cpt_train、scripts.distill_train 和 scripts.chat_dpo。三个入口共享 scripts.stage_train，分别用 --source-dir、--output-dir 和 --validation 指定来源、输出和验证集。详见 [训练路线](training_routes.md)。

下文记录 RSI 单设备训练使用的 scripts.post_train.run 接口。它额外检查通用保留集，并在发布前要求领域指标改善。

## WSL 使用

指定 NANOCHAT_BASE_DIR 为实际运行根目录，替换源标签、源步数和文件名。每个文件为 UTF-8 JSONL，每行一个对象。训练、验证、通用保留集及可选回放集按去除首尾空白的文档或提示检查交集。近重复及语义泄漏仍需单独审计。

~~~json
{"text":"领域正文，通用保留集和回放集也用这种格式。"}
{"prompt":"什么是质数？","teacher":"teacher-v1","response":"大于 1 且只有 1 和自身两个正因数的整数。"}
{"prompt":"1+1 等于几？","chosen":"2","rejected":"3"}
~~~

依次为 CPT、KD、DPO 样例。每阶段 train 与 valid 使用同一格式。教师可来自外部，也可用本地聊天模型从仅含 prompt 的文件生成，生成后应人工或用任务验证器验收。空回答、未结束和工具标记会中止本地生成。

~~~bash
rsi_stage() {
  python -c 'from scripts.post_train import run; import sys; run(sys.argv[1], sys.argv[2:])' "$@"
}
root="${NANOCHAT_BASE_DIR:?请先指定运行根目录}"
base="$root/base_checkpoints"
chat="$root/chatsft_checkpoints"
common=(--steps 100 --save-every 25 --general general.jsonl --device cuda)
rsi_stage cpt --source "$base/base-v1" --source-step 5000 \
  --output "$base/domain-v1" --train domain.jsonl --valid domain-dev.jsonl \
  --replay general-train.jsonl --replay-ratio 0.2 "${common[@]}"
# 后续 SFT 初始化可指定 --model-tag domain-v1 --model-step 100
python -m scripts.kd_generate --source "$chat/teacher" --source-step 500 \
  --prompts prompts.jsonl --output teacher.jsonl
rsi_stage kd --source "$base/domain-v1" --source-step 100 \
  --output "$chat/student-v1" --train teacher.jsonl --valid teacher-dev.jsonl "${common[@]}"
rsi_stage dpo --source "$chat/student-v1" --source-step 100 \
  --output "$chat/pref-v1" --train pairs.jsonl --valid pairs-dev.jsonl --beta 0.1 "${common[@]}"
~~~

## 损失、恢复与验收

- CPT 在 BOS 后监督全文，回放比例是每步抽取通用样本的概率。BPB 按总负对数似然除以 ln(2) 和原始 UTF-8 总字节数计算。参考 [ModelScope ms-swift 预训练模板](https://github.com/modelscope/ms-swift/blob/main/docs/source_en/Instruction/Pre-training-and-Fine-tuning.md)。
- 序列 KD 对教师回答和结束符计算平均交叉熵，屏蔽提示。参考 [LLM-KD](https://github.com/transducens/LLM-KD)。
- DPO 对同一提示下两个回答分别求监督 token 对数概率之和。用更新前的源模型预计算参考差值，优化 -logsigmoid(beta × (策略差值 − 参考差值))。恢复时从原始源模型重算。参考 [HF TRL](https://huggingface.co/docs/trl/dpo_trainer)。
- 使用上述目录时，中间步位于运行根目录下 stage_work/检查点族/标签。保留源模型和原始数据，原命令追加 --resume 25。源 ID、清单摘要、数据字节哈希、配置必须一致。每步按种子加步号抽样。输出目录必须为空，重新实验使用新标签。
- 保存前要求领域 BPB 或 KD/DPO 验证损失严格下降，通用 BPB 增量默认最多 0.02，可用 --max-bpb-increase 修改。DPO 同时报告原始 chosen 胜率、相对源模型的奖励准确率和平均奖励差。后两项使用 beta 乘以策略与参考对数概率差值之差，平局计为未胜。控制台打印每步损失与前后指标，成功时 meta 文件保留末步损失、基线、结果和来源。拒绝时保留已写的中间步。上述阈值为实验默认值。上线前还需用独立测试集运行 base_eval/chat_eval，检查生成质量、数学正确率等能力变化，避免以验证损失代替能力评测。

## 第二轮复核

- scripts/chat_sft.py 默认开启 --load-optimizer。CPT 的单组 AdamW 与 SFT 的 MuonAdamW 参数组不兼容。CPT 最终发布只携带模型、词表及元数据，SFT 按现有逻辑新建优化器。CPT 中间步仍保存优化器。参考 [魔搭 ms-swift 模型与训练状态保存选项](https://swift.readthedocs.io/en/v3.8/Instruction/Command-line-parameters.html)。
- 验证集上的 KD 和 CPT 交叉熵按有效目标 token 总数归一化。DPO 仍按偏好对平均。领域 BPB 和交叉熵共用同一轮前向结果。参考 [nanochat BPB](https://github.com/karpathy/nanochat/blob/master/nanochat/loss_eval.py) 和 [TRL 回答监督](https://huggingface.co/docs/trl/sft_trainer)。
- 仅支持恢复协议 V2，恢复时校验实际精度和注意力后端。低精度参数用 FP32 保存 AdamW 更新，计算仍遵循模型激活精度。训练显存占用可能增加。
- 在 WSL 项目根目录使用 python -m pytest -q tests/test_{post_train,checkpoint_manager,chat_sft_offline,chat_rl_checkpoint}.py 。CUDA BF16 用例在缺少相应设备时跳过。
