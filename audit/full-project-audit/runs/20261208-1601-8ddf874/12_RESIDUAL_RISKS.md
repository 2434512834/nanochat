# 剩余范围

- LCCC 正式发布被门禁阻止。此次真实语料复查只纳入完整 valid/test 和 32 条 train。
- 云端没有 cargo、ruff、uv，未安装依赖。Python 编译检查和直接调用 pytest 已运行。
- 原生 FA2/FA3 从单 GPU gate 跳过。NCCL 多卡、生产长训、大规模语料的吞吐与峰值内存未做正式验收。
- 基线锁定后并行编辑的 LCCC 发布模块不在本轮已验证快照。
