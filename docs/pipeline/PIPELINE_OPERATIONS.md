# 单机训练编排与原生部署

执行器面向单机 Linux 单 Rank。配置为版本化 JSON，`validate` 和 `plan` 可以在开发机运行。运行根目录必须位于源码目录外。配置由受信任的操作者编写，原生 CLI 的参数仍需遵守各阶段的约束。执行器使用 argv 和固定入口，设置 Hugging Face 离线环境变量。系统级网络隔离由运行环境提供。

```bash
python -m scripts.pipeline validate --config pipeline.json
python -m scripts.pipeline plan --config pipeline.json
python -m scripts.pipeline run --config pipeline.json --dry-run
python -m scripts.pipeline run --config pipeline.json --root /data/nanochat/runs --run-id pilot
python -m scripts.pipeline status --root /data/nanochat/runs --run-id pilot
python -m scripts.pipeline resume --root /data/nanochat/runs --run-id pilot
python -m scripts.pipeline cancel --root /data/nanochat/runs --run-id pilot
python -m scripts.pipeline report --root /data/nanochat/runs --run-id pilot
```

配置顶层为 `{"schema":"nanochat.pipeline.v1","stages":{...}}`。每个阶段声明 `type`、`args`、`inputs`、`outputs`。输入按角色映射到 `{"path":"/absolute/file","sha256":"sha256:…"}` 或上游的 `stage.role`。输出按角色映射到运行目录下的 `work/…` 文件。参数可用 `@input:角色`、`@input_dir:角色`、`@output:角色`、`@output_dir:角色` 和 `@work`。这些引用必须分别占一个 argv 元素。BASE 和 SFT 等原生入口的命名规则决定输出文件位置。

准备好的 tokenizer 可通过 `tokenizer_import` 放入 `work/tokenizer`。建议声明 tokenizer 的全部 sidecar、数据切片、manifest、审计报告及父模型文件，以便校验字节和建立依赖。阶段成功要求子进程返回 0、声明的输入保持一致、声明的输出都能计算摘要。可复用阶段会重新验证已提交的输入与输出。

运行记录保存在 `state.sqlite`，每次尝试单独写日志。对于支持原生恢复的训练阶段，可配置完整的 `resume_args`。操作者应使用阶段的实际 checkpoint 选择器和相同训练契约。配置、源码或运行环境指纹变化时使用新 run ID。尚未登记但已经出现在目标位置的输出会转为 `BLOCKED`，应检查该 checkpoint 或另开运行。取消会终止当前子进程组并保留诊断和已写的 checkpoint。

## 原生部署包

导出保留原生 checkpoint 权重和 tokenizer 字节，manifest 绑定编号 checkpoint、tokenizer 指纹和文件 SHA256。CPU 与 CUDA 的实际运行精度由原生加载路径决定。包应放在源码外的独立目录。

```bash
python -m scripts.checkpoint.native_package export --base-dir /data/nanochat/runs/pilot/work \
  --source sft --model-tag pilot --step 2 --package /data/nanochat/packages/pilot
python -m scripts.checkpoint.native_package inspect --package /data/nanochat/packages/pilot
python -m scripts.checkpoint.native_package validate --device-type cpu \
  --package /data/nanochat/packages/pilot --report /data/nanochat/reports/pilot-validation.json
python -m scripts.checkpoint.native_package serve --device-type cuda \
  --package /data/nanochat/packages/pilot --port 8000
python -m scripts.checkpoint.native_package healthcheck \
  --package /data/nanochat/packages/pilot --port 8000
```

候选服务验收时应核对 `/health` 的 checkpoint 和 tokenizer 指纹并发送实际生成请求。模型晋升和历史回滚仍从现有 `scripts.self_improvement.experiments` 命令执行，带显式审批与 `--expected-release`。部署包和线上流量切换目前由操作者控制。现有 INT8 导出和加载入口仍由 `python -m quantization` 提供。
