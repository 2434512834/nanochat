# INT8 导出及部署

真实 Dense 和 GQA Base step 3 均通过 TorchAO 0.15.0 导出、清单校验与新进程 prefill/decode。单位置复现复用了 Dense 权重和 tokenizer，只把输入 manifest 的 sequence_len 设为 1。修复前子进程以 Invalid smoke-test tokens or model context 退出，修复后生成完整包，校验 BOS prefill 和缓存位置。上下文提供第二个位置时仍强制验证 cached decode。

| Base 权重 | test 监督位置数 | INT8/BF16 logits 相对 L2 差 | top-1 一致率 |
| --- | ---: | ---: | ---: |
| Dense | 32 | 2.996% | 93.75% |
| GQA | 32 | 2.890% | 87.50% |

量化仅覆盖投影层。模型、tokenizer 和清单摘要均受校验，现有回归包含权重篡改和拒绝覆盖。测试位置少，量化质量的发布阈值需要用目标评测集确定。仓库目前支持该 CUDA INT8 工作流。ONNX/GGUF/INT4 无受支持的导出入口。

GQA SFT step 2 也完成真实 INT8 导出。以空的 NANOCHAT_BASE_DIR 启动新进程，先验证 Python audit hook 拒绝 DNS 调用，再加载包并完成 prefill/decode。宿主机拒绝 unshare -n，系统级隔离验收 BLOCKED。可追溯的全 24 条测试 BPB 见 [评测](METRICS_RELIABILITY_AUDIT.md)。

| 包 | manifest SHA256 |
| --- | --- |
| Dense Base step 3 | 21f8a2835b3d237995c9c89c731a2bcd7a13effb2b8217bd583a3d1aa5a12acf |
| GQA Base step 3 | ae081d4573c10756eddcc032512db370b2d932ca4d0f3104b1a0541b8681605c |
| GQA SFT step 2 | b6fa7c6900c5c897fca5f0f0de969c82ab7ccb2b19ba0d2def6708092d31313e |
