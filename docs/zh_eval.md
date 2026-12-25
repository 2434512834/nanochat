# 中文课程评测

## 开发前记录

本次基线为 main 的 ce3656fa。工作树已有训练、评测和实验改动，尤其
`eval/loss_eval.py`、`eval/strict*.py`，全部保留。项目约定 WSL Linux、
Python 3.10 以上、torch 2.9.1。本轮只开发，不启动环境验证。

现有 fixed_eval 支持按题打分和自生成历史，绑定对使用固定的两道四位码题。
课程行含完整监督对话、三联反事实及开放题，无法直接按该协议判定。
既有推理、工具和盲评模块可复用。模型是否具备相应能力仍未知。

本次拟增加 `scripts/zh_eval.py`、`eval/zh_generation.py`、
`eval/zh_scoring.py`、`tests/test_zh_eval.py` 和本文。调用链从本地
JSONL 字节快照和 checkpoint 进入 build_model、Engine.generate_steps、
collect_generation，按模式调用 scaling.search 或只读 Session，随后逐题计分、
按协议汇总和发布，开放题交给 faithfulness_review。

重点风险是参考历史泄漏、生成窗口少计、非正常结束误判、无效 JSON、
修订器接触答案、工具越权、缺项和混合协议改变分母。后续在 WSL 先做
异常输入、分组、校准、首错、权限、预算、回退和原子发布单测，再以原生
checkpoint 检查 CPU FP32 与 GPU 低精度、KV 边界、双历史及耗时显存。
评测不更新参数，不改训练游标、优化器、CUDA Stream 或分布式调度。
