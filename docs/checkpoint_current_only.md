# 当前检查点格式整改

## 1. 修改摘要与基线

修改前 main 为 658e86f，领先本地 origin/main 一个文档提交。受跟踪文件干净，保留已有未跟踪的实验、备份、产物和 SSH 配置。云端 Linux 使用 A800 80GB、PyTorch 2.9.1+cu128、CUDA 12.8。参考仓库回归规范和 2026-12-13 优化审计。目标为仅接受当前 nanochat v2 完整检查点，删除历史恢复分支。历史文件只读，无自动转换。

## 2. 影响范围与验收计划

训练保存 → 原子发布和清单 → 自动选步或指定步 → 模型、分词器及各 rank 优化器 → BASE/SFT 等续训、推理和评测。风险为部分入口绕过校验、旧配置触发静默补值、续训轨迹变化、误隔离不支持的文件。检查版本、配置摘要、权重、分词器、数据游标、RNG 和训练策略，回归损坏回退、跨阶段加载、多 rank 和真实训练。保留独立的 HF 模型、分词器工具与显式实验配置。

### 已实施的改动

- `nanochat/checkpoint_manager.py` 的 `_read_metadata`、`_read_model_state`、`load_optimizer_checkpoint` 和选步共用 v2 校验。无版本、v1、未绑定配置、旧聊天协议在读取权重前失败。缺失参数由严格加载报错。普通文件损坏仍按用途检查和回退，版本不兼容时停止选步。
- 删除 `scripts/migrate_checkpoint_tokenizer.py` 和推理、评测的 `--allow-unverified-tokenizer`。保存时也检查聊天状态与分词器切分规则。独立分词器转换与 HF 入口保留。
- `model_config.py`、`chat_protocol.py`、`gpt.py` 和训练入口移除历史字段推断、精度 B、新旧对话模板分流。DSA 要求显式反向策略，Qwen4 要求显式流配置。名字中带 legacy 的初始化、显式消融选项与检查点自动兼容区分处理，默认训练算法不变。
- `base_train.py`、`base_rng.py`、`dataset.py`、`dataloader.py` 要求当前学习率、验证协议、完整 RNG、无损打包、游标和读入进度。保留对无数据清单的原始 Parquet 文件的全量哈希。
- `chat_sft.py`、`chat_sft_core.py`、`chat_rl_state.py`、`campaign.py` 等只接受当前聊天协议和相应 v3 续训状态。删除历史调度推算和缺失字段自动填充。BASE 来源带计划或优化器峰值时必须保存学习率缩放系数。
- `optim.py` 检查 Muon 计算精度及二阶矩。后训练 AdamW 对新训、恢复同样使用 FP32 可训练嵌入表。辅助 MTP 层在构造该阶段优化器前冻结。旧优化器组布局可能被拒绝。
- 按此变更的边界判断格式。旧日期产生但完全符合现行格式的文件仍可读取。新运行请使用新的模型标签。此次没有迁移、覆盖或删除已有检查点。

## 3. 历史 Bug 防复发

| 风险类别 | 关联性与核验 |
| --- | --- |
| CUDA 异步和生命周期 | CUDA 参数恢复、预取测试。未覆盖全部多流和 CUDA Graph |
| 数值稳定 | 梯度、裁剪、AdamW、Muon 状态测试。额外的 MHA 逐位对照存在下述限制 |
| 训练正确性 | BASE、SFT 连续与重启，含 DSA，CPT、蒸馏、DPO、RL 入口及更新验证。未做正式长训 |
| 采样与上下文 | 当前系统消息边界、监督掩码、历史模板拒绝。未改采样数学 |
| KV 与注意力 | 配置、权重恢复、推理及短序列输出。未改 KV 分配，未做长会话压力测试 |
| 检查点 | 清单、摘要、选步、标签、损坏、信号中断、进程退出、拒绝不完整状态 |
| 数据与分词 | 分片指纹、顺序、无损打包、跨 rank 游标和分词器绑定 |
| 分布式与优化器 | 双进程 Gloo、分片校验、故障传播、状态恢复。多卡 NCCL 未验证 |
| 性能和质量 | Python 编译检查与按仓库 CRLF 规则的差异检查。性能未专测 |

## 4. 问题与处置

| 级别 | 现象与原因 | 处置和回归 |
| --- | --- | --- |
| P1 | 旧检查点可以补造残差参数、恢复不完整的随机数状态或绕过分词器绑定 | 移除兼容入口，验证旧格式提前失败、缺参失败和现行格式精确恢复 |
| P1 | 单独去除历史批量推算后，缺少缩放系数的旧测试起点会令 SFT 学习率放大 32 倍 | 明确拒绝缺字段的训练来源。测试起点写入 0.03125，保留原始学习率与轨迹断言 |
| P1 | 旧顺序游标未保存行偏移，错误恢复可能重复样本 | 检查顺序游标与行组大小，回归跨分片双 rank 顺序 |
| P1，独立限制 | A800 MHA 的中断与连续更新在第 3 步出现微小差异，原始基线亦复现 | 见第 6 节。保持逐位判定，未放宽容差或改写 Muon 数学 |

## 5. 测试结果

云端 Ubuntu 22.04，Python 3.11，单张 NVIDIA A800 80GB PCIe。WSL 不可用，经用户授权使用隔离的云端 Linux 副本。分批验证，按测试项目去重，修正后重跑受影响组。命令使用 Bash 花括号展开。

```bash
export OMP_NUM_THREADS=1 NANOCHAT_RUN_SFT_TRAJECTORY=1 WANDB_MODE=disabled
export CUBLAS_WORKSPACE_CONFIG=:4096:8 NANOCHAT_OFFLINE=1 HF_HUB_OFFLINE=1
python -m compileall -q nanochat scripts eval tests
timeout 700 python -m pytest -q --tb=short tests/test_{base_signal_resume,base_four_step_resume,sft_trajectory,lr_policy,sft_early_stopping,sft_recipe_resume,audit_repairs}.py
timeout 600 python -m pytest -q --tb=short tests/test_{checkpoint_manager,model_config,model_optimization_config,chat_protocol,tokenizer,chat_sft_core,chat_sft_offline,learning_audit,dataset,training_config,training_integrity_review,text_integrity,text_refinement,text_profiles,chat_rl_checkpoint,checkpoint_faults,precision_policy}.py
timeout 600 python -m pytest -q --tb=short tests/test_{dataloader_resume,document_boundaries,distributed_dataloader_config,cpu_prefetch,embedding_precision_optimizer,optimization_audit_regressions,optim,optimizer_numeric_audit,optimizer_gradient_policy,matrix_optimizer}.py
timeout 600 python -m pytest -q --tb=short tests/test_{stage_training,stage_input_integrity,parallel_stage_routes,chat_rl_state,chat_rl_entry_smoke,rl_stage_source,reasoning_loop,review_dpo_pair,qwen4_teacher,inference_weights,infer_bench,campaign,campaign_budget}.py
python -m pytest -q --tb=short tests/test_{dataset,dataloader_resume,document_boundaries,distributed_dataloader_config,cpu_prefetch,embedding_precision_optimizer,optimization_audit_regressions,optim,optimizer_numeric_audit,optimizer_gradient_policy,matrix_optimizer}.py
python -m pytest -q --tb=short tests/test_{campaign,campaign_budget,checkpoint_manager}.py
python -m pytest -q -rs --tb=short tests/test_{optim,optimizer_numeric_audit,optimizer_gradient_policy,matrix_optimizer,model_config,precision_policy,embedding_precision_optimizer,lr_policy,base_four_step_resume}.py
```

本地执行 `git -c core.whitespace=cr-at-eol diff --check`。云端验证目录为 `/hy-tmp/lifecycle.9UW8xW/ckclean`。同级目录保留测试日志，属于实例临时磁盘。传输压缩包经 SHA-256 核验。首次传输尚未结束就解包的副本已弃用，结果未计入。

| 组别 | 执行记录 |
| --- | --- |
| 训练入口 ft5 | 51 通过 |
| 加载、协议、配置等 fm8 | 428 通过，1 跳过，另有 9 个子测试通过 |
| 数据与优化器 fd5 | 154 通过。含 dataset 的 fd7 复测 169 通过 |
| Muon 精度字段收紧后 fo9 | 优化器、精度、学习率和 BASE 真实入口复测 116 通过，1 项 FP8 跳过，均为已统计项目 |
| 阶段训练、推理、调度 fs5 | 155 通过，1 项旧调度测试失败。修正为训练和评测都拒绝未绑定 SFT，补齐调度测试的模拟元数据。fc8 覆盖 campaign、campaign_budget、checkpoint_manager 的 103 项全部通过 |
| 合计 | 按上面四组测试去重，修正后 789 通过，0 个遗留失败，1 跳过。A800 不满足 FP8 测试要求的 SM 8.9。未执行全仓库测试 |

## 6. 数值正确性

- CPU 真实入口测试覆盖 BASE 连续 4 步与 2+2 步，比较输入、Loss、梯度、权重、优化器状态、RNG、数据游标和验证 BPB。SFT 包含中断、SIGTERM、DSA 和有限预算恢复。
- 额外 CUDA 实验在隔离目录复制 `tests/test_base_four_step_resume.py`，用下列命令将 CPU 设备与 CUDA RNG 缺省断言替换为 GPU 设备与 CUDA RNG 存在断言。沿用原测试禁用编译、逐位比较的规则。该实验单独计数。
```bash
mkdir -p ../ck5_gpu && sed -e 's/"--device-type=cpu"/"--device-type=cuda", "--cuda-graph=off", "--compute-dtype=float32", "--strict-fp32"/' -e 's/\["cuda"\] is None/["cuda"] is not None/' tests/test_base_four_step_resume.py > ../ck5_gpu/test_gpu_base.py && PYTHONPATH=$PWD/tests:$PWD timeout 360 python -m pytest -qs --tb=short ../ck5_gpu/test_gpu_base.py::test_base_four_updates_match_two_plus_two
```
- A800 MHA，按连续和中断两条路线分别对比原始代码与本次代码。每条路线 1–4 步的梯度、权重、优化器状态逐位一致，见 `diag_gpu/compare_final.log`。本次修改没有放大观测到的差异。
- 同一代码内比较连续训练与中断续训，MHA **FAIL**。第 3 步原始梯度一致，梯度范数约 4.02796944，RNG 和组策略一致。首个差异出现在 Muon 二阶矩及 MLP 投影权重，最大绝对差分别为 8.85e-9 和 6.46e-10。第 4 步观测到的权重最大差为 3.73e-9。原始基线也有相同差异。额外启用 PyTorch 确定性算法仍未通过。未定位到底层运算，不能据此保证 GPU MHA 精确续训。
- A800 DSA，4 步与 2+2 步逐位一致，首末步平均目标 Loss 分别为 5.57539628 和 5.55422783。仅为短程恢复验证，无法据此判断中文学习或复制能力。最终额外 GPU 复测见 `fg9.log`，两项中 1 通过、1 失败。

## 7. 性能对照

未在可比条件下对照吞吐量、峰值显存、耗时或变化百分比。未测大型检查点的文件校验开销。测试期间数据盘可用约 33 GiB，无需增加存储。

## 8. 最终结论

**PASS WITH LIMITATIONS**。当前检查点清理和定向回归通过。额外 GPU MHA 精确续训门槛仍为 FAIL，不能宣称所有后端均可逐位恢复。未启动 D32 或修改已有训练目录。
