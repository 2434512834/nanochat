# 文本分类核查表回归

`tests/data/fixtures/text_review_workbook.jsonl` 保留核查表六个工作表的 257 条原始回归用例和行号。三个 pytest 文件覆盖 L01–L12 分类、清洗、营销信号、对话去重和批次规则。新增的 BASE 语言构成用例位于仓库根目录下的 `tests/data/fixtures/base_language_composition_cases.jsonl`，由当前版本的 `tests/data/test_profile_base_dialogue.py` 运行。

在 WSL 仓库根目录执行 `bash audit/text-review-workbook/run.sh`。脚本使用 `.venv/bin/python`，也可以通过 `PYTHON` 指定装有项目测试依赖的 Linux Python。脚本在临时目录展开原审计基线 `d869b7be6f085e70ce38b1af0523a1a6adc77dbc` 并运行原始测试。缺少该提交时，脚本会从 `origin` 获取。
