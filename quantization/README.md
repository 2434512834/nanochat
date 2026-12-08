# NanoChat INT8 量化

本目录提供手工导入的 INT8 量化入口、导出器和部署包加载器。

```text
quantization/
  inbox/
    model_000100.pt
    meta_000100.json
    tokenizer/
  output/
    <package-id>/
```

- 每次投放一组同一 checkpoint 的标准模型权重、原始配套元数据，以及训练时使用的完整 Tokenizer 产物目录。上面的 step 仅作示例，两个文件须保留原名。分布式分片先通过仓库现有流程 materialize。
- 在仓库根目录的 WSL 环境执行 `python -m quantization --input-dir quantization/inbox`。命令发现恰好一组输入并验证 checkpoint 身份和 Tokenizer 指纹后启动导出。投放文件本身不会触发后台任务。
- 部署包输出到独立版本目录，已有目录拒绝覆盖。部署包自带 Tokenizer，第一轮通过本目录的命令导出、检查及验证。模型文件和部署包留在本地。
- 首版使用 INT8 权重、BF16 激活，量化 Transformer 投影，保留 LM Head、Embedding 和 KV Cache 的现有路径。

## WSL 命令

使用独立的 GPU 环境，以便保留已有 CPU 环境。命令从仓库根目录运行。

```bash
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/nanochat-quantization"
uv sync --locked --extra gpu --extra quantization
uv run --no-sync python -m quantization --input-dir quantization/inbox
uv run --no-sync python -m quantization --inspect-package quantization/output/<package-id>
uv run --no-sync python -m quantization --validate-package quantization/output/<package-id> --device cuda:0
```

导出器默认使用当前 CUDA 设备，并解析为带索引的设备。输出目录可用
`--output-dir` 指定。导出成功前会启动一个使用空 `NANOCHAT_BASE_DIR`
的新进程，重新加载部署包并完成 Prefill 和单 token Decode。

旧 checkpoint 缺少持久化权重摘要时，导出器会计算 SHA256 并在 Manifest 标记
`legacy: true`。Tokenizer 指纹在新旧输入中均需与元数据匹配。

## 已核验的兼容性

WSL 的 RTX 4060 Ti 已通过 PyTorch 2.9.1+cu128 和 TorchAO 0.15.0 的 CUDA 探测。仓库自带的 `.venv` 当前是 CPU 版，探测使用了另一个已有的 CUDA 环境。

- NanoChat 的自定义 Linear 保留 INT8 权重，输入和输出为 BF16。Profiler 捕获到 dtype 拷贝和矩阵乘，需用真实模型测量临时显存和延迟。
- 单层 GPT 的融合与非融合 QKV 均通过保存、恢复、Prefill 和 KV Cache Decode 探测。单个 Linear 已通过新进程的 `weights_only=True` 加载。
- 恢复 TorchAO 张量时须使用带索引的设备，例如 `cuda:0`。直接使用 `map_location="cuda"` 已实测导致 `assign=True` 失败。

## HTTP 部署

```bash
python -m chat.serve_http --model-package /data/nanochat/packages/int8-release \
  --device-type cuda --host 127.0.0.1 --port 8000 --continuous-batching
```

使用包时省略 `--source`、`--model-tag` 和 `--step`。导出包独立提供 tokenizer 与权重。服务启动时会重新核验清单和包文件，`/health` 中的 `checkpoint_sha256` 表示源模型，`deployment_artifact_sha256` 表示实际 INT8 包，并参与缓存与采样身份绑定。

## 压缩统计与 CUDA 回归

`reports/module_report.json` 分别记录整模 BF16 参数字节数、含 scale 的量化参数字节数和序列化权重文件大小。共享的 Embedding 与 LM Head 权重只计一次。`--inspect-package` 的 `package_size_bytes` 是包内所有文件的总字节数。运行时峰值显存需单独测量。

CUDA 回归覆盖 GQA 的融合和非融合投影、tied 和 untied Embedding、BPE 和 Word Tokenizer。可用 `python -m pytest -q tests/quantization -m gpu --require-gpu` 单独运行。用例使用合成 checkpoint，实际模型质量和显存以同源 BF16 对照验收为准。
