# 训练实验与联合强化学习

在 WSL 项目根目录执行。先准备独立的训练、验证和开发集，以及与模型一致的分词器。

## 规模与消融

```bash
.venv/bin/python -m scripts.scaling_law runs/scaling.example.json --output outputs/scale01
.venv/bin/python -m scripts.ablation runs/ablation.example.json --output outputs/abl01
```

默认打印计划。添加 --execute 逐个启动独立的 base_train 进程。输出目录必须是新目录。base 中使用去掉前导双横线的训练参数名。布尔值 true 发出开关，false 省略开关。若需关闭默认打开的选项，应使用解析器支持的 no- 开关。可在 base 中指定 dataset-path。小实验可把 core-metric-every 和 sample-every 设为 -1，仅保留 BPB 验证。

- 规模实验取 depths 与 steps 的笛卡尔积，以实际参数量 P、计划执行完成的名义训练 token 数 T 和最终验证 BPB 拟合 log(BPB) = c + a log(P) + b log(T)。设计矩阵秩不足时只报告数据。小网格拟合仅供探索。MoE 使用总参数，不能当作相同计算量的比较。
- 消融自动运行 baseline 和每个 variants 覆盖配置。建议每次改变一个因素。固定数据、种子、总 batch 和步数。delta_bpb 为实验减基线，负值表示改善。一个种子不能证明统计显著性。
- 每次运行记录 plan.json、逐项 result.json 与 summary.json。训练未完成或缺少最终验证时停止，不把部分结果纳入拟合。训练检查点仍由 base_train 的保存设置管理。

## 阶段和评测

```bash
.venv/bin/python -m scripts.stage_pipeline runs/training_cycle.example.json
.venv/bin/python -m scripts.eval_matrix capabilities --check --config eval/capabilities.example.json
```

先替换示例中的数据路径和门槛。v2 在 base 后允许连续多个 cpt，各自设置语料、步数、回放和验证门槛。长上下文使用 context。联合训练 joint 后、dpo 前可插入 agent。每个正式阶段都需要独立验证门槛。评测规则见 ../eval/README.md。

## 在线强化学习与轨迹

```bash
.venv/bin/python -m scripts.chat_rl --multi-task --help
.venv/bin/python -m scripts.rlvr_train --help
.venv/bin/python -m scripts.agent_train --help
.venv/bin/python -m scripts.rejection_sampling --source "$MODEL" --source-step 100 --prompts prompts.jsonl --output verified.jsonl --reject-samples 8
```

chat_rl 默认延续 GSM8K。--multi-task 选择 RLVR 参数和混合验证器，直接运行 rlvr_train 时用 --verifier=mixed。通过 --task 名称 文件 和 --sampling-schedule 分配额外语料，示例见 training_cycle.example.json 与 joint_schedule.example.json。--rollout-workers 与 --prefetch-groups 控制同一策略更新内的并发。

agent_train 的训练和验证 JSONL 每行都要有 agent_steps。示例为脚本化环境，动作通过精确匹配后才返回观察，最后通过指定验证器评分。观察内容不参与策略损失。没有接入真实外部工具或开放环境。

```json
{"prompt":"查询订单 A 的状态","agent_steps":[{"action":"lookup(A)","observation":"A 已发货"}],"verifier":"exact","answer":"已发货"}
```

拒绝采样对每条带答案的 prompt 最多尝试 N 次，保留第一个通过验证的结果。多步任务要求所有动作和最终答案都通过，输出带 teacher、seed 和 messages 的蒸馏轨迹。输出路径不能已存在。

## 模型实验

- 默认稠密、MTP 关闭、跨层残差关闭。--residual-span=2 每两层合并一次块输入与输出，末尾不足一个跨度的层保持原样。--mtp-depth=1 开启额外预测。
- --attention=dsa --dsa-top-k=128 或 --attention=gdn+qsa --qsa-budget=128 使用现有实现。混合注意力需要至少四层和全长窗口。
- --model-type=moe --experts=4 --expert-top-k=2 启用排序分桶路由。路由计数会同步到主机，需要在目标硬件测试吞吐。
- CPT、蒸馏、DPO 和 RLVR 的实验开关 --ffn-sharding=tp 按隐藏维度切分稠密 FFN，ep 按专家分配 MoE。单进程使用所有可见 CUDA 卡，至少两张，不能同时启用多进程数据并行。注意力、嵌入、共享专家和参考模型仍在主卡。加载时主卡需要容纳完整模型。保存时合并模型权重，优化器恢复需保持原拓扑。未实现跨节点通信或全模型 FSDP。
