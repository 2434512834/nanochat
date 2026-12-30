# Run 4：RTX 3090 云端验收记录

本次在用户确认的 RTX 3090 24GB（SM86）实例上执行。软件环境与原始结果保存在
`outputs/final-acceptance/run4-3090/`。此记录只描述实际完成的测试；
3090 结果不能视作 4090 性能数据。

## 已通过

| 项目 | 结果 | 证据 |
| --- | --- | --- |
| ModelScope LCCC 数据与 tokenizer | train 6,692,291；val 19,986；test 9,971 篇；tokenizer SHA-256 `1cc33265…a86b7d6` | `environment.json`、`base1000/eval/` |
| 长上下文训练与断点续训 | 8,192、32,768、131,072、524,288、1,048,576 token 均完成；完整运行和恢复运行 checkpoint 逐位相同 | `long-probe/*/result.json` |
| 1M token 资源 | 80,348 参数探针模型，3 次 GPU 更新，峰值 reserved 22.05 GiB | `long-probe/1048576/result.json` |
| 43M 模型恢复 | 100 步训练在第 50 步中断后恢复，模型与优化器等状态逐位相同 | `resume43/comparison.json` |
| LCCC BASE 1000 步 | val BPB 2.614870（19,986 篇），test BPB 2.608891（9,971 篇）；两个 split 均读完 | `base1000/eval/` |
| 编译模式 | A（Compile Only）和 B（Graph Only）均通过；C（Compile + Graph）搭配 `sdpa-flash` 完成 4 步 | `modes/` |
| MX-QAT 删除后 | 277 个 pytest 用例及 8 个子测试通过；Python compileall、BASE 与 Chat CLI 帮助通过 | `mx-clean-tests.log`、`base-help.txt`、`chat-help.txt` |
| 推理回归 | Engine、连续批处理、KV/Prefix Cache、旧 tokenizer 映射和推理权重共 154 个用例通过 | `inference-regression.log` |
| 稀疏后端入口收敛 | QSA/DSA 定向回归 71 passed、13 skipped；3090 支持 QSA Triton，DSA Indexed 硬件门槛未满足 | `sparse-backends-tests.log` |
| 真实 checkpoint 推理 | 第 1000 步 BF16 checkpoint 用外部 FA2 加载；11 个输入 token 得到有限 logits，并直接生成 16 个 token | `post-mx-inference.log` |

## 留待统一复核

| 项目 | 当前结果 | 证据 |
| --- | --- | --- |
| 检索门槛 | 128 token 即失败：固定样例 3/3，held-out 0/3，独立样例 0/30；按用户要求暂停后续检索测试 | `retrieval.jsonl` |
| BF16 数值阈值 | FA2/GQA 梯度和首步更新等共 20 例未满足现有严格阈值；78 例通过、14 例跳过。FP32 稀疏诊断误差较低，尚不能据此判定实现错误 | `bf16-fa2-tests.log`、`fa2-fp32-precision.jsonl`、`sparse-fp32-diagnostic.log` |
| C + 外部 FA2 | Torch 2.9.1 + FA2 的显式 CUDA Graph 捕获在第 3 步报 `CUDAGeneratorImpl::current_seed`；相同 C 模式搭配 `sdpa-flash` 通过 | `modes/C.log`、`modes/C-sdpa.log` |

后端回归另有 163 passed、28 skipped；执行策略回归 102 passed，
对应 `backend-tests4.log` 与 `policy-tests.log`。这些日志保留了具体用例。

MX-QAT 训练入口、模型分支、配置和专用脚本已移除。`nanochat/mx_quant.py`
保留用于推理期 PTQ 的 MXFP4 打包与 MXFP8 激活格式。历史普通 checkpoint
若保存 `mx_qat=false`，仍可按原始摘要验证并加载；`mx_qat=true` 明确拒绝。
