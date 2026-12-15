# 仓库入口与调用关系

基线为 `main` 的 `b7ceb4792cbb065b1d8690565f175d7ac3ee65b4`。最终验证快照由这个提交加审计补丁组成。逐文件哈希见 [source.sha256](source.sha256) 和 [metrics.json](metrics.json)。

| 环节 | 实际入口与依赖 |
| --- | --- |
| 数据接入 | `data.cli` 的 inspect、validate、convert、verify、near-duplicates、split-audit 等命令进入 `data.dataset_reader`、`data/parquet` 和 `data/data_auditor/data_reader`。`data.verifiable_tasks` 负责可验证任务的生成与划分。 |
| 分词器 | `scripts.tok_train` 通过 `nanochat.dataset` 取训练分片，以 `RustBPETokenizer` 训练并绑定可移植快照。另有 `tok_eval`、`tok_benchmark`、快照迁移入口。 |
| Base | `base_preflight_launch` 或 `base_train` → `training_config` / `flash_attention` → `dataloader` / `token_cache_reader` → `GPT` → `MuonAdamW` → `loss_eval` / `checkpoint_manager`。 |
| SFT | `chat_sft` → 载入 Base 或 SFT 断点 → LCCC 或任务混合 → `chat_protocol` / `chat_sft_core` / `sft_admission` → `GPT` / `MuonAdamW` → 验证及检查点。 |
| RL | `chat_rl` → 匹配 GSM8K 划分的 SFT 断点 → `Engine` rollout → `chat_rl_rollout` / `chat_rl_state` → `GPT` / `MuonAdamW` → 检查点。 |
| 推理 | `chat_cli`、`chat_eval`、`fixed_eval`、`context_eval`、`infer_bench` 通过 `load_model` 取得模型和 tokenizer。生成经过 `ContextPolicy`、`Engine`、`KVCache` 和响应解析。 |
| 评测 | `base_eval` 的 BPB、CORE 和生成样例，`chat_eval` 的 ChatCORE 任务适配，`fixed_eval` 的中文固定题，`context_eval` 的长上下文，`precision_compare` 的精度比较。 |
| 缓存 | Parquet row-group LRU 和元数据临时 IPC 位于 `dataloader`，离线 Token 缓存由 `data.parquet.token_cache` 写、`token_cache_reader` 读，SFT 准入缓存用 SQLite，模型内部保存 RoPE 表与推理 KV Cache。 |
| 分布式 | `common` 初始化进程组。Base、SFT 和 RL 按 rank 分配数据与监督数，`optim` 负责 reduce-scatter、all-reduce 和 all-gather，`checkpoint_manager` 负责 rank 分片提交，`runtime_consistency` 核对精度和注意力配置。 |
| 配置与编排 | `runs/4060.yaml` 和 `runs/4060.sh` 编排 LCCC 链路，`runs/acceptance.sh` 提供 CPU、GPU 和正式质量门禁，另有 runcpu、speedrun、miniseries、scaling_laws。依赖和 pytest 配置在 `pyproject.toml` / `uv.lock`，数据配置在 `data/parquet/datasets.example.yaml`，未发现独立 `configs/` 目录。 |

`GPT` 提供 Dense Transformer 和 MHA/GQA。FFN 支持 ReLU² 和 SwiGLU。优化器由 AdamW 参数组和 Muon 矩阵组组成，两者共享 `MuonAdamW` 的调度、梯度归约与断点存储。

检查点的主入口是 `save_checkpoint`、`load_checkpoint_with_tokenizer`、`load_optimizer_checkpoint` 和 `load_model`。恢复还按训练入口验证数据、游标、策略、tokenizer 与运行身份。辅助入口提供保留计划、标签与旧格式迁移。

完整的受版本控制文件清单可由 `git ls-tree -r --name-only b7ceb479` 或 [source.sha256](source.sha256) 重建。

## 最近 20 次提交

~~~text
b7ceb47 Sync local training pipeline and audit updates
29926fc Update chat protocol, tokenizer, and training runtime
e91ed92 Sync cloud-verified training, data, and inference fixes
11265b4 Sync local single-GPU training and evaluation updates
9f0c725 Sync local attention isolation and preflight changes
d63508f Sync local attention preflight and RL updates
1016a54 Sync local campaign, acceptance, and training updates
1c00d6c Sync local training, evaluation, and campaign updates
22b0964 Sync local evaluation and experiment changes
130bb76 Sync local evaluation and experiment changes
4b23164 Sync local training and offline execution updates
22f835d Sync local model optimization changes
ab60202 Sync local evaluation, training, and documentation
28a1ce8 Sync latest local training updates
524da0d Sync local data pipeline and training changes
2d11cfd Sync local training and dataloader changes
01c291b Sync main with the local nanochat workspace
5217e0d Replace main with the local nanochat snapshot
5a0720b Publish local code and text review regression inputs
8ca0779 Expand dialogue profile regression coverage
~~~

