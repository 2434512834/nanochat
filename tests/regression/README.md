# 历史回归

在仓库根目录使用项目测试环境运行 `python tests/regression/run.py`。入口执行整个 tests，包括此目录的清单自检。单独运行 pytest tests/regression 只检查清单和报告逻辑。各次记录保存在 .pytest_cache/regression/ 独立目录，清理缓存前请归档 results.xml 和 risks.json。XML 含具体失败信息，可能含本地路径。

九份 TSV 对应 docs/regression-audit-policy.md 第四章，保留交叉条目。模型生成与注意力优先看 4、5，数值问题看 2。新增风险时同步更新规范及对应 TSV，测试列用空格分隔模块名（去掉 test_ 前缀）和函数名组成的 module.test_function，缺少关联填 -。同名方法和参数化样本合并统计。修复时在对应模块加最小复现，验证修复前失败和修复后通过。

investigate 表示相关测试失败或报错，需按 XML 复核根因。incomplete 表示缺失或跳过。unmapped 仅登记。related_tests_passed 仅代表关联测试通过，不能证明整个风险已排除。退出码保留 pytest 失败，已关联项不完整时也返回非零，未关联项不阻断。GPU、多卡及性能需要另行实测。

特别复核 4.2.8 和 4.4.3。当前 test_top_k_keeps_all_cutoff_ties 要求保留截断点所有并列项，不能作为严格限制 K 的证据。旧 checkpoint 按当前版本拒绝策略核对。
