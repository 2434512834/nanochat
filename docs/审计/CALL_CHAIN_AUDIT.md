# 调用链与触发条件

逐个函数、文件与行号见 [清单](NON_LLM_CODE_INVENTORY.md)。箭头表示数据或控制流。

## 推理

1. scripts/chat_cli.main → resolve_generation_config → condition_prompt → tokenizer.render_next_turn → chat_protocol → Engine.generate_steps → model.forward → sample_next_token。批量入口 generate_batch 也迭代同一生成器。GPT.generate 是独立的直接采样实现。
2. 工具打开且生成 python_start → _advance_calculator 收集表达式 → python_end → use_calculator → AST 计算或字符串计数 → 预算允许时压入 output_start、结果、output_end → mask=0 → 下次 forward。无效或超预算时无完整结果注入。python 标记本身没有触发通用 Python 解释器。
3. AssistantResponseParser.feed → _consume → close → parse_completion → 显示正文或结构化段。CLI 普通文本还可在正文为空时显示完整工具结果。历史保留已生成序列。纯模式从请求开始禁止上述工具路径，模型自己采到的标记仍是普通模型输出。
4. scripts/infer_bench 自然生成、BASE 示例、RL rollout、独立探针均可能走默认工具模式。固定步长基准不代表真实自然停止。不能把某次 CLI 的权限推断为所有进程的权限。

## 数据与训练

- verifiable_tasks.generate_split → answer_for → JSONL → chat_sft 数据加载。reasoning_corpus.generate_splits → 按任务选择构造器 → _finish_row → 教师消息。arithmetic_corpus.read_tables → make_case → integer_answer、步骤、验证段。渲染监督序列并训练，聊天未导入这些生成器求解输入。
- GSM8K.get_example → 工具段标签 → render_supervised_conversation。chat_rl.get_batch → render_completion_prompt 去尾 → Engine → reward → 优势与训练更新。run_gsm8k_eval 只做验证统计。训练奖励是有意的学习信号。
- arithmetic_run._run 和 reasoning_run.train、score_test → run_module → subprocess.run 启动独立模块。语料预检和重叠检查不产生对话候选。

## 评测

- reasoning_eval → load_split(check_teacher=False) → _ordered_groups → 首轮用户加空占位，后续使用实际生成历史 → 所有预测完成 → _score_response → verifier.score_completion → 完整语料重验。上下文不足记录失败，不用标准答案补历史。
- fixed_eval → case_groups → 将前轮助手逐一换成 local_predictions → collect_generation → 汇总后 score_case。聊天任务生成后再 evaluate，HumanEval.evaluate → execute_code → 成功布尔值。没有从评分结果到生成请求的边。
- precision_compare 选独立题 → 固定预测 → 另做参考答案损失前向。CORE、类别评测和训练损失是判别或教师强制指标，不能作为纯生成证据。context_eval 将待找的事实显式放入输入，关闭工具后测查找能力。
