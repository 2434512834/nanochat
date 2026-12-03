# 下载 Excel 清单中的数据集

在 WSL 的仓库根目录运行以下命令。Python 3.10 或更新版本即可，下载时无需读取 Excel 原文件。

```bash
# 列出主表 136 条记录和可选来源
python3 -m acquisition.download_workbook_datasets

# 查看第 127 行 IFEval 的来源及版本
python3 -m acquisition.download_workbook_datasets --row 127

# 下载第 127 行的第 1 个来源
python3 -m acquisition.download_workbook_datasets \
  --row 127 --source 1 --output-dir /mnt/d/data/chat/acquisition/eval
```

脚本读取 [已有数据集清单](../data/acquisition/workbook_datasets.json)。行号与 Excel 主表一致，第二张表中的 8 条教材记录对应主表第 130–137 行。下载结果以 `row-127-source-1/` 这样的目录保存。每次显式选择一个来源，下载范围取决于来源类型、固定版本和文件筛选规则。直链来源仅包含该文件。部分条目仅列有替代数据，条目中的备注说明适用范围。

来源标记包括 `original`（原始来源）、`official`（官方发布）、`mirror`（镜像）、`replacement`（替代）和 `evaluation_reference`（相关评测数据）。访问受限的 Hugging Face 数据集，需要先在发布页取得授权，并在当前 WSL 会话配置 `HF_TOKEN`。

如需先验证链接和小样本，可使用原有的 `python3 -m data.acquisition.download_workbook_datasets --row 127 --output-dir /mnt/d/data/chat/acquisition/samples`。
