# 测试结果

| 测试 | 结果 | 云端日志 |
| --- | --- | --- |
| 基线 CPU 离线门禁 | 605 通过、13 跳过、18 未选中，133 个子测试通过 | round13-cpu.log |
| 修复前定向试验 | 4 失败、2 通过 | round13-red.log |
| 修复后定向试验 | 4 通过、2 子测试通过 | round13-green.log |
| 修复版 CPU 离线门禁 | 609 通过、13 跳过、18 未选中，135 个子测试通过 | round13-fixed-cpu.log |
| 修复版单 GPU 门禁 | 16 通过、2 跳过，原生 FA2/FA3 不可用 | round13-fixed-gpu.log |
| 补跑 CPU 门禁未执行的 CUDA 参数 | 25 通过，含同组 CPU 可执行参数 | round13-extra-cuda.log |
| 实际 Base CPU FP32、CUDA FP32/BF16 | 三组均验证断点一致及硬预算 | round13-real-*.log |
| 实际 Mid 与 SFT CUDA BF16 | 两组均验证断点一致 | round13-stages.log |
| HTTP 格式检查 | 4 次非法请求分别返回 400 | round13-http.log |
| 原始 LCCC 发布检查 | BLOCKED，30032 条真实样本 | round13-corpus.log |
| Python 编译检查 | PASS | round13-start.log |
| Rust cargo、ruff、uv 命令 | BLOCKED，离线环境缺少对应命令 | round13-start.log |

所有日志位于 /hy-tmp/nanochat-branch-review。pytest 门禁同时输出 XML 和 JSON。单 GPU 命令使用 pytest -m "gpu and not network" --require-gpu，CPU 门禁使用 CUDA_VISIBLE_DEVICES="" 与 pytest -m "not (gpu or network)"。
