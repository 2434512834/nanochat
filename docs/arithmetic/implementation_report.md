# 四则运算推理适配实现

基线 Git 提交为 `ae495b28cc9800dbc2de9b4f821b6a0e9d6f024f`。用户原始 JSONL 保留在原位置。算术语料、短程权重和评测产物发布到独立云端目录，仓库提交不包含这些产物。

| 文件 | 改动 |
|---|---|
| [data/arithmetic_corpus.py](../../data/arithmetic_corpus.py) | 导入和核对八表，按有序题去重，生成中文题面、三种监督目标和来源清单，发布全量与短程数据。 |
| [data/reasoning_corpus.py](../../data/reasoning_corpus.py) | 公开共用出版入口，统一校验分片和语料清单。新增算术分组与三臂区域结构检查。 |
| [nanochat/reasoning/arithmetic.py](../../nanochat/reasoning/arithmetic.py) | 签名、独立整数答案、推导骨架和逆运算。 |
| [nanochat/reasoning/verifier.py](../../nanochat/reasoning/verifier.py) | 扩展算术 goal，复用原有步骤求值与输入引用规则，增加逐步及严格 C 组判断。 |
| [scripts/reasoning_eval.py](../../eval/reasoning_eval.py) | 新增已见题诊断、算术分组和可解释的过程分数。保留旧任务的可选校验语义。 |
| [experiments/arithmetic/arithmetic_run.py](../../experiments/arithmetic/arithmetic_run.py) | 固定预算的薄编排，复用 tokenizer、BASE、SFT、checkpoint 和生成入口。核对三组曝光和分区统计。 |
| `tests/test_arithmetic_*.py` | 验证独立计算、输入错误、文件摘要、等价题组、依赖、计划、校验、EOS 和短程预算。 |

Tokenizer、GPT/GQA、BASE、SFT 核心、分区 Loss、Chat Protocol、Engine、checkpoint 管理和现有训练配置保留原实现。训练采用普通中文预训练文本和同一个正式 BASE，A/B/C 只改变 SFT 监督内容。结果见[短程验收报告](../../实验报告/专项测试/smoke_test_report.md)。
