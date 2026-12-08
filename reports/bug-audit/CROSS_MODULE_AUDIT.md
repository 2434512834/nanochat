# 第二轮跨模块 BUG 审计

基线为本地 main 的 7b4d1b3 加上一轮保留的工作树改动。在 Linux、RTX 5060 Ti 16 GiB、Python 3.11、PyTorch 2.9.1+cu128 上验证。云端目录为 /hy-tmp/nanochat-branch-review。

| ID | 级别 | 缺陷及根因 | 状态 |
| --- | --- | --- | --- |
| LC-01 | P1 | 显式位置编号用最大位置决定 RoPE 容量，却允许重复位置绕过输入 token 数上限 | 共享输入检查同时约束 token 数；CPU/CUDA 回归 |
| EX-01 | P2 | INT8 部署自检始终给 cached decode 预留一格，导致合法的单位置模型无法发布 | 用 BOS 保证可 prefill；由上下文决定是否继续 decode；真实 CUDA 回归 |

确认 2，修复 2，未修复 0。P0 0，P1 1，P2 1，P3 0。下列计数按验收项分组，各自只计一次。

| 状态 | 数量 | 范围 |
| --- | ---: | --- |
| BLOCKED | 3 | 实际多卡 NCCL/FSDP2、FA2/FA3 原生 CUDA 内核、操作系统级断网隔离 |
| NOT TESTED | 8 | 全量 LCCC 近重复、SFT 多步精确恢复、DPO/RL 真实继承、生产规模长上下文和评测、跨平台导出复验、完整依赖 CVE/SBOM、完整 fuzz/变异覆盖、小时级运行 |
| N/A | 1 | 仓库无受支持的 ONNX/GGUF/INT4 导出入口 |

LCCC-base 的 Base 和 SFT 小规模试跑通过，可开始同规格预跑。正式训练需先按目标模型、上下文、语料规模和硬件通过预跑。当前 CUDA/TorchAO 组合可以导出 INT8，并用内部离线检查完成独立加载。正式 SFT 的首要门禁是目标批量下 assistant mask、数据指纹与断点恢复，Base 的首要门禁是目标硬件与目标长度的训练/显存预跑。

[数据血缘](DATA_LINEAGE_AUDIT.md) · [长上下文](LONG_CONTEXT_AUDIT.md) · [导出](MODEL_EXPORT_AUDIT.md) · [测试](TEST_QUALITY_AUDIT.md) · [资源稳定性](LONG_RUNNING_STABILITY_AUDIT.md)

云端证据文件为 `round4-export-before.log`、`round4-export-after.log`、`round4-gqa.log`、`round4-sft.log`、`round4-probe.log`、`round4-heldout.log`、`round4-offline.log`、`round4-soak-before.log`、`round4-soak-after.log`、`round4-clean.xml`。产物保存在同级目录，实际 Base 与 SFT 训练各自保留数字检查点及报告。

全量复跑为 575 passed、5 skipped、102 subtests passed，耗时 255.76 秒，退出码 0。本轮代码与云端五个变动文件经 LF 规范化逐文件 SHA256 相同。短周期 CUDA decode p50 为 1.7641 → 1.7487 ms，见 [持续运行](LONG_RUNNING_STABILITY_AUDIT.md)。

另外 3 个环境依赖跳过项已在隔离依赖目录全部补跑通过。综合两次结果，578 项通过、2 项原生 FA2/FA3 用例未覆盖。
