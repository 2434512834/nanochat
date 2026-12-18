# 测试报告

2026-12-16，WSL Linux，项目 /mnt/d/Python/nanochat。最终回归 **223 passed in 10.89s**。

```bash
~/.venvs/nanochat-fa2-cu128/bin/python -m pytest -q tests/test_{engine,generation_config,arithmetic_eval,reasoning_corpus,fixed_eval,chat_eval_report,precision_compare,core_eval_validity,context_eval,reasoning_protocol,reasoning_run,arithmetic_corpus}.py
```

初次环境 nanochat-py312 的 tiktoken 0.12.0 与项目要求 0.11.0 不符，178 通过、1 失败。切换已有 nanochat-fa2-cu128 后复测通过，未放宽版本检查。

## 来源对照

tests/test_engine.py 的 test_pure_llm_provenance 对每个提示都强制测试模型提出同一个 2+3 调用，再给出 X 和终止符。故意让正文偏离预期，观察是否发生替算。工具测试检查实际强制序列，纯模式用失败钩子捕获任何状态机调用，逐个核对输出、掩码和事件。

|输入|纯模式|工具增强|
|---|---|---|
|2+3|原序列|插入结果 5|
|extract a73b|原序列|插入结果 5|
|reverse 123|原序列|插入结果 5|
|copy 042|原序列|插入结果 5|
|uppercase cat|原序列|插入结果 5|
|double 2 then add 1|原序列|插入结果 5|

12 个组合均通过。工具结果来自模型请求中的表达式。纯模式没有将 X 改成正确答案。test_pure_override 覆盖 JSON、CLI 及冲突权限。test_no_gold_and_scoring_after_generation 检查拒绝 gold、空占位、两次生成后两次评分。CORE 测试按新的无同池示例要求更新了原断言。

覆盖 Engine、配置、算术评测与语料、推理语料与协议、固定评测、聊天报告、精度比较、CORE、上下文和推理运行器。未跑全仓所有测试、真实权重准确率、完整训练、多机并发或外部任意代码安全验证。这些结果证明受测生成路径的来源行为，不能用于估计模型答题能力。
