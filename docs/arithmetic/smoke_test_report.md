# 算术适配云端短程验收

2026-12-15（北京时间），RTX 5060 Ti，16,311 MiB，PyTorch 2.9.1+cu128，BF16。源码基线为 `ae495b28cc9800dbc2de9b4f821b6a0e9d6f024f`。证据根目录是云端 `/hy-tmp/nanochat-arithmetic-adaptation-20261215`。

| 阶段 | 结果 | 证据 |
|---|---|---|
| 正式语料发布 | PASS。8 个原表、619 条合法输入、616 道有序算式，各生成 A/B/C 全量开发及独立封存包。 | `smoke/corpus-v1/`，包含 `audit/source_manifest.json`、重复统计和每个分片的 manifest。 |
| 现有回归及新增测试 | PASS。完整云端测试 1,092 通过、88 跳过。最终算术专项回归 59 通过。 | `gate-lf.log`、`candidate-tests.log`。首次跑发现 Linux 副本中已有 Bash 文件 CRLF 和测试期望文案错误，修复隔离副本换行并更正断言后通过。 |
| 正式 Tokenizer | PASS。从中文 LCCC 样本重新训练，实际 13,000 token，9 个特殊 token。中文、符号、负号、数字、协议标题完整往返。 | `smoke/base/tokenizer.log`、`smoke/base/tokenizer/training_manifest.json`、`candidate-preflight.json`。 |
| 初次短程预检 | BLOCKED。在 BASE 前被等曝光门禁拦下。四题候选的 A/B/C 串长为 185 / 1,094 / 1,644 token，B/C 超出单行容量 1,025。 | `smoke.log`、`smoke.exit`、`smoke/run_manifest.json`。 |
| 修订后预检 | PASS。保留相同模型、数据隔离和预算，短程选两道已见题，使用已训练 Tokenizer 和实际 SFT packer 做无优化器模拟。 | `cohort-candidate/`、`candidate-preflight.json`、`candidate-dry.log`。 |
| BASE、A/B/C 更新、训练 checkpoint、续训、实际自由生成 | 未执行。按失败即停的要求，第一次短程在分词器之后停止，修订后的验证没有执行任何模型 optimizer step。 | `smoke/` 下不存在 BASE 或 SFT 检查点目录。 |

## 修订后的两题队列

固定两题是 `-8 - (-3)` 和 `-8 ÷ (-2)`。完整发布的 616 道题未删减。自动化算术测试、开发集、封存集仍覆盖四则。

| 臂 | 发布语料渲染 P50/P95/最大 | 两题合计 token | 模拟监督 token（4 个 microbatch） | 模拟填充输入位置 |
|---|---:|---:|---:|---:|
| A | 46 / 53 / 53 | 101 | 20 | 3,692 |
| B | 252 / 359 / 362 | 614 | 1,960 | 1,640 |
| C | 394 / 492 / 496 | 889 | 3,060 | 540 |

每臂的两个题目在模拟中各出现 4 次。表中监督及填充数来自只读 packing 模拟，实际梯度、显存、训练吞吐、恢复一致性和正确率需完成短程后测定。

## 复现原始门禁

在云端 `project-lf` 目录用既有 Python 环境运行下列命令。它重读四题原始候选和已训练 Tokenizer，仅执行编码与门禁。预期抛出 B 组 1,094 token 超出单行容量的错误。

```bash
python -B -c '
from pathlib import Path
from experiments.arithmetic.arithmetic_run import check_tokenizer
from scripts.reasoning_run import read_config
p = Path("../smoke")
check_tokenizer(p / "base", p / "corpus-v1", p / "smoke-cohort",
                read_config(Path("runs/reasoning_smoke.yaml")))
'
```

后续短程使用修订后的两题队列，在新的输出目录再启动同样的 3 步 BASE、每臂 2 步 SFT。此次没有启动后续训练，也没有提高预算。
