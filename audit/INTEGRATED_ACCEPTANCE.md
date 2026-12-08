# NanoChat 审计修复与云端验收

改动保存在本地工作树。云端使用独立目录运行选定修复及相关测试，未提交、未推送 GitHub。云端语料原件在 `/hy-tmp/nanochat-branch-review/corpus/{train,valid,test}.gz`。

## 修复与整合

| 问题 | 本轮处理 |
| --- | --- |
| Base 的目标 token 数可能向上取整到完整更新 | 新增 `--max-train-tokens` 硬上限。按实际批量调度计算可完成的整步数，恢复时从 checkpoint 继承并核验 |
| 单 token loss 有限，BPB 累加仍可能溢出 | CPU/CUDA 在每批求和前转入 FP64 并以 FP64 归约，字节数仍用 INT64。MPS 使用支持的 FP32 路径 |
| 加权 z-loss 的中间值可能先溢出 | 先乘系数，再计算受限二次项和线性尾项，规避无效分支的平方 |
| Base/Mid/SFT 的累计 loss 窗口可在更新前变成非有限值 | 保留已在工作树的窗口级有限性检查及定向回归 |
| LCCC 采样失败后留下正式目录，同路径无法重试 | 校验输入后写入同文件系统暂存区，核对 SHA 后原子发布，拒绝覆盖已有目录。量化导出复用目录发布函数 |
| 原多轮清洗入口缺少冻结源文件、单轮入口和全局证据 | 新增独立的 `data.sft.audit_dialogue_corpus`。按原 split 审计，保留输入 SHA、记录位置、可用上游 ID、原始和规范化指纹、清洗结论及重复冲突位置。严格保留完整问答，发布前二次核对源文件 |
| 简单合并或先去重可能掩盖跨集合泄漏 | 发布门禁优先运行。通过后仅移除同集合、同类型、规范化消息及截断策略等价的副本。移除记录能追溯到最终保留项，指纹与发布清单可复核 |

## 云端回归

环境为 RTX 5060 Ti（16 GiB）、Python 3.11、PyTorch CUDA。整合快照全量测试 **604 通过、2 跳过、108 个子测试通过**。对最后的小幅清洗改动，重新运行定向回归 **8 通过**，并复跑真实语料验收。全量测试包含云端验收快照的代码和测试，未覆盖本地同时开发的无关工作树改动。

| LCCC-base 实际测试 | 结果 |
| --- | --- |
| Base 硬上限，CPU FP32、CUDA FP32、CUDA BF16 | 255 个 token 槽位上限、每步 64 个槽位，三种配置均完成 3 步、实际消耗 192 个槽位。连续 3 步和断点恢复 1+2 步在各自精度内一致 |
| Mid/SFT 实际 CLI，CUDA BF16 | 连续 3 步和断点恢复 1+2 步的模型、优化器与持久化训练状态一致。最后验证 BPB 分别为 3.681366 和 5.731596 |
| Base 采样 | 从原始 train、valid、test 各取 500 条作为输入，采样 CLI 发布通过。缺少输入时同一命令可重试，失败时正式目录不存在 |
| SFT 混合发布 | 64 条真实样本通过，train 为 32 单轮及 8 多轮，val 为 16 单轮及 8 多轮。输入顺序反转后审核结果一致，输入 SHA 不变。13,000 词 BPE、上下文 128 的有效监督 token 分别是 1,238 和 856。训练侧 `LocalSFT` 加载成功，单轮与多轮按 1:2 独立采样 |
| 原始 valid/test 精确重叠 | 确认 3 对，原始行号分别为 4625/3371、8160/6510、11351/9626。门禁生成诊断报告并阻止训练产物发布 |
| 全量 valid/test 门禁 | 用 20,000 条 valid、10,000 条 test 及 32 条 train 样本实测，报告 206 组跨集合问题、153 组单独计数的监督冲突，结果为 `BLOCKED`。总耗时 14.47 秒，约 2,075 条/秒，进程峰值 RSS 约 55.9 MiB。文件 SHA 阶段约 0.004 秒，SQLite 分组与诊断阶段约 1.00 秒 |

日志位于云端 `/hy-tmp/nanochat-branch-review/`，包括 `round11-final-tests.log`、`round11-corpus-verified.log`、`round11-stages.log`、`round11-real-corpus-verified.log`、`round11-heldout.log`。`round11-heldout/audit/findings.jsonl` 记录全量评测集合的证据。

## 验收范围

全量 train 的新清洗和正式发布尚未验收。原始评测集合存在实际泄漏，需要先人工裁决重复与监督冲突。缺少上游对话 ID 时，内容互不重叠的上游片段无法凭 ID 关联。近似重复的中文标注覆盖率、跨单轮/多轮自动移除后的训练配比、真实多卡 NCCL、原生 FA2/FA3 及正式长训仍待验证。当前同问同答但不同历史和部分共享监督目标只报告候选。

相关历史证据见 [训练缺陷清单](full-project-audit/BUG_FINDINGS.md)、[补充模型审计](supplemental-model-audit/REPORT.md)、[分布式审计](distributed-lifecycle/DISTRIBUTED_AUDIT.md) 和 [LCCC 全量只读审计](text-corpus-final/FINAL_REPORT.md)。
