# 文字语料代码审计

GitHub 远端只有 main（a09a2ce），没有附件要求的 dev。按门禁停止代码修改和正式发布，保留当前工作树已有改动。

| 级别 | 项目 | 核验结果与修复方案 |
| --- | --- | --- |
| P1 | LCCC 采样失败留下输出目录 | data/base/sample_lccc.py:67 在校验源文件前创建输出目录。云端缺输入复现首次 FileNotFoundError，原命令重试 FileExistsError。最终指纹检查也晚于正式文件写入。应先冻结输入，在同文件系统暂存，验证源和输出 SHA 后原子发布且拒绝覆盖。 |
| P1 | SFT 清洗缺少冻结输入身份 | data/sft/prepare_dialogue_sft.py:152 产出记录路径、策略和数量，入口没有接收冻结输入 SHA 的合同，也没有结束前复核。正式发布应复用稳定文件指纹和 Manifest 校验。并发改写场景未经故障注入。 |
| P1 | 原始 valid/test 精确重叠 | 全量审计发现 3 个完整对话跨 valid 和 test。正式发布前应锁定评测并隔离副本。未删除或重新划分原始样本。 |
| P2 | 单轮入口覆盖缺口 | 现有对话清洗明确拒绝单轮，符合多轮入口的原契约。单轮应复用 normalization、协议和安全校验。现行首问分组和完整监督上下文隔离须分开统计。 |

可复用 data_catalog 的来源、指纹、重复和 Benchmark 检查，以及 data_integrity 的 Parquet/Manifest 对账；Base 继续复用 prepare_pretrain_data，SFT 继续复用 prepare_dialogue_sft 和 sft_audit。数学、工具、偏好和 RLVR 各自保留协议，真实来源未全量验收。近似候选暂不用于正式删除。

缺输入复现证据目录为 /hy-tmp/nanochat-branch-review/round10-text-audit/sample-repro.fEWUhp。见 [全量只读结果](text-corpus-final/FINAL_REPORT.md)。
