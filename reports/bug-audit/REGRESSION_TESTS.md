# 回归测试

运行位置为云端 `/hy-tmp/nanochat-branch-review`。基线来自上一轮已对账的云端源码，GitHub 在线 clone 超时，因此重用该基线副本。修复版在独立工作目录运行。

| 证据 | 日志 |
| --- | --- |
| 基线全量、修复版全量和 JUnit | `round3-baseline-local.log`、`round3-all.log`、`round3-all.xml` |
| packed 目标、输出路径、checkpoint 报告和配对评测 | `round3-targeted-final.log`，20 项通过 |
| CUDA 数据错位故障注入和修复对照 | `round3-dataloader-before.log`、`round3-dataloader-after.log` |
| LCCC-base 真实同步/异步 CUDA BF16 BASE 与恢复 | `round3-real.log`、`round3-sync-async.log` |
| 真实数据 loader 吞吐和小样本自由生成 | `round3-perf.log`、`round3-fixed-answer.log` |

历史问题通过全量套件及真实路径共同检查。外置 FA2/FA3、真实 SIGKILL、CPU/GPU OOM 注入、NCCL 多卡和任意多 token stop 不在本轮通过项内。

最终全量基线 567 通过、5 跳过、102 个子测试通过。候选 572 通过、5 跳过、102 个子测试通过。跨 stream 注入的 test fixture 随后补强，新的 7 项定向测试全部通过，见 `round3-final-new-tests.log`。本地与云端实际源文件按统一换行对账，基线 380 个源码和配置文件的摘要为 `69e8809894a14abd54300c0742ebbd10a4e27f9d457b53e26da13099fb768d0d`，候选 381 个为 `dd9a0bb3daee0075673fcfaffe8b10ce24a628e400ab849ec53866752b0afa08`。

| 历史线索 | 本轮状态 |
| --- | --- |
| 加权 Liger、Paged KV 回滚、SFT 冲突、Python/Rust 分词 | PASS，已跑全量历史回归 |
| BASE 文档 Attention Isolation | N/A，现有 BASE 为连续 packing |
| BPB 字节表、checkpoint 资产指纹 | PASS，已跑历史回归 |
| train/valid/test 隔离 | PASS，限本轮 LCCC-base 已选样本和现有精确去重测试，全量语义泄漏 NOT TESTED |
| 多 Seed checkpoint 身份 | PASS，报告身份/attestation 夹具；真实跨种子混合 NOT TESTED |
| Prompt 截断、DataLoader 游标 | PASS，历史测试和真实 BASE 恢复 |
| 分布式 rank 状态 | PASS，限已有 CPU/Gloo 夹具；真实多 GPU NCCL BLOCKED |
| API stop、空评测集 | PASS，限已支持的 token stop 和既有空集退出检查；任意多 token stop N/A |
| 输出背压、延迟定义 | PASS，已跑连续批处理和 runtime benchmark 语义测试 |

真实 CUDA 对话评测对空 JSONL 明确退出 1，并生成 0 条转次的报告，见 round3-empty.log。
