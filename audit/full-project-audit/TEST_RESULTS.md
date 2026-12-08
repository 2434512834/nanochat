# 回归命令及结果

云端根目录为 `/hy-tmp/nanochat-branch-review`，修复代码运行于 `audit-final`。日志保存在根目录。环境为 Ubuntu 22.04、Python 3.11.12、PyTorch 2.9.1+cu128、RTX 5060 Ti 单卡。复用前一轮已经校验的 LCCC-base train、valid、test，无新增数据下载。

| 测试 | 实际执行方式 | 云端日志 |
| --- | --- | --- |
| 修复前对照 | `python -m pytest -q tests/evaluation/test_loss_eval.py tests/model/test_gpt_loss.py tests/training/test_training_schedules.py tests/integration/test_authenticated_base_resume.py`，57 通过、38 子测试通过 | `audit-before-tests.log` |
| 最终全量回归 | `NANOCHAT_DTYPE=float32 python -m pytest -q tests --junitxml=../audit-all-final.xml`，549 通过、5 跳过、102 子测试通过 | `audit-all-final.log`、`audit-all-final.xml` |
| GPU/CPU 范数与 BPB | `python -m pytest -q tests/inference/test_base_sampling_context.py tests/training/test_gradient_clipping.py tests/evaluation/test_loss_eval.py`，22 通过 | `audit-final-targeted.log` |
| 新增梯度与训练停止 | `pytest -q tests/model/test_gpt_loss.py tests/integration/test_authenticated_base_resume.py -k 'weighted_loss_and_gradients or zero_global_supervision or early_stop'`，10 通过 | `audit-new-tests.log` |
| 训练生命周期 | `pytest -q tests/integration/test_authenticated_base_resume.py tests/inference/test_base_sampling_context.py`，11 通过 | `audit-lifecycle.log` |
| 真实数据 BASE | `data.base.prepare_pretrain_data` → 语料认证 → `scripts.base.base_train` → `tasks.base.base_eval` | `audit-real-cpu-final.log`、`audit-real-gpu-final.log` |
| RustBPE 训练 CLI | `scripts.tokenizer.tok_train`，LCCC-base 18 条、1,500 字符、384 词表，诊断运行显式使用 unaudited-data 模式，产物校验和发布完成 | `audit-tokenizer-cli.log` |
| 性能回测 | `scripts.base.bf16_linear_ab --n-layer 4 --n-embd 512 --sequence-length 128 --batch-size 2 --vocab-size 8192 --warmup 6 --iterations 18 --accumulation 4` | `audit-perf-src.json`、`audit-perf-audit-final.json` |

真实 BASE 使用固定取样并按文本去重，输入 128 条 train、64 条 valid、24 条 test。训练对照使用 T=32/B=1，同样初始化分别运行连续三步与 checkpoint 1 恢复两步，并复核与最新和最佳 checkpoint 绑定的评测。认证流程内使用固定的小词表；RustBPE 训练 CLI 的产物独立验证。

| 真实 BASE 回测 | 训练循环最终验证 BPB | 独立 CLI 验证 BPB | 连续／恢复 |
| --- | ---: | ---: | --- |
| CPU FP32 | 8.061536 | 8.060788 | 参数与优化器状态逐位相同 |
| CUDA FP32 | 8.080388 | 8.090694 | 参数与优化器状态逐位相同 |
| CUDA BF16 | 8.080352 | 8.090608 | 参数与优化器状态逐位相同 |

独立评测每个 split 实际处理 64 个输入 slot、63 个计分 token 和 63 字节。两种 dtype 的 BPB 分别报告，保持同设备、同 dtype 的恢复对照口径。

CUDA BF16 独立 test split 评测使用 24 条 LCCC-base 测试文档，抽取 64 个输入 slot、63 个计分字节，BPB 为 **8.098598**。运行 `data.base.prepare_pretrain_data` 与 `tasks.base.base_eval --eval bpb --heldout-bpb-label lccc-test`。报告为 `audit-lccc-heldout-eval.json`。相对输出路径缺陷的回归 15 项通过，见 `audit-path-tests.log`。

CUDA 专用门禁 `NANOCHAT_DTYPE=float32 python -m pytest -q tests -m gpu --require-gpu --gate-report ../audit-gpu-gate.json` 通过，7 通过、2 跳过。BF16 已另由真实训练和性能回测执行。Rust 分词器 `cargo test --locked --offline --manifest-path nanochat/tokenizer/rustbpe/Cargo.toml` 通过 4 项原生测试。

云端源码复核覆盖全部 378 个已跟踪文件，按路径排序，并统一 CRLF/LF 后对路径及内容摘要计算 SHA-256。两处新增测试另比对文件摘要，本地与云端一致。已跟踪源码合成摘要为 `067b3fa0ed4585dd2b1ea04c67e3d5830f667d8f53efe9c2332b1ec96245ab2b`。
