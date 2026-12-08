# 测试质量

LC-01 从错误接受变为要求拒绝，同时验证在上限的正例。EX-01 基线用真实训练权重导出失败，修复后真实导出通过，并加入 CUDA 端到端回归。测试从实际生产入口执行。

核心数学测试含独立显式注意力、FP64 gradcheck、手算 weighted CE 及 Liger CUDA 梯度差分。负例含指纹不匹配、权重篡改、不可覆盖输出、坏分片、停止和断连。初跑云端终端继承 NANOCHAT_TOKENIZER_TYPE=bpe，影响 WordTokenizer 用例。复跑主动清理进程的 tokenizer/base 路径设置。测试没有通过调整旧断言放宽门槛。完整 fuzz 计划、变异覆盖率和大规模故障注入尚未验收。

干净环境的全量结果为 575 passed、5 skipped、102 subtests passed。5 项由 langdetect 缺失（2）、openpyxl 缺失（1）、原生 FA2/FA3 不可用（2）导致。JUnit XML 为云端 round4-clean.xml。已按 LF 规范化校验五个修改文件的 SHA256 与本地完全一致。

随后把 langdetect 1.0.9 与 openpyxl 3.1.5 装入云端独立测试目录，原先 3 个缺依赖用例专项复跑全部通过。两次结果按不同用例合计 578 项通过、2 项硬件/原生内核未覆盖，另有 102 个子测试通过。专项证据在 round4-optional.log。
