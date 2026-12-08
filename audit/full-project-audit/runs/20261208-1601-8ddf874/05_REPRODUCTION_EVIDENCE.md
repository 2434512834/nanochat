# 修复前后对照证据

在原版源码上仅覆盖新增测试，得到 4 个失败结果。包括旧 SFT 发布覆盖空目录、非法 truncation 的 TypeError，以及流水线接受两种无效输出路径。Base 入口已能拦住注入点创建的目录，此次把最终的存在性检查与发布合并为排他操作。

应用修复后执行：

```
python -m pytest -q tests/data/test_dialogue_cleaner_consistency.py tests/training/test_pipeline.py -k 'during_finalization or non_string_truncation or directories_used_as_files'
```

实际结果为 4 通过和 2 个子测试通过。原始日志是 round13-red.log 和 round13-green.log。
