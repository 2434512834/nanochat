# 纯文本训练验收

从仓库根目录运行。验收脚本生成彼此独立的中英文、数字与多轮对话数据，在临时目录调用真实数据入口、Tokenizer、Base、SFT 和 Chat CLI。stdout 为 JSON，子进程状态写入 stderr。

```bash
python -m scripts.verify_text_training --device-type=cpu --mode=all > cpu.json
python -m scripts.verify_text_training --device-type=cuda --mode=all > cuda.json
NANOCHAT_RUN_SFT_TRAJECTORY=1 python -m pytest -q tests/test_sft_trajectory.py
python -m pytest -q tests/test_base_signal_resume.py tests/test_checkpoint_faults.py \
  tests/test_checkpoint_selection.py tests/test_text_training_reference.py tests/test_optimizer_numeric_audit.py
```

## WSL 实测

运行环境为 Linux Python 3.10.20、PyTorch 2.9.1+cu128 和单张 RTX 4060 Ti。严格 FP32 实验比较连续训练 8 步与第 4 步退出并在新进程续跑到第 8 步。Base 使用 SIGTERM，对照禁用预取与启用环形预取。SFT 使用保存后进程退出，比较预取深度 0 和 2。两设备各自的 8 步样本身份、输入、目标、损失、实际 LR、梯度、参数更新、最终权重、优化器、RNG 和数据状态均逐位相同。SFT 首次更新前模型权重和继承的优化器矩与 Base 一致。

| 指标 | CPU | RTX 4060 Ti |
| --- | ---: | ---: |
| Base Val BPB | 4.740706 | 4.741189 |
| SFT Val BPB | 6.832577 | 6.835566 |
| SFT Test BPB | 6.824211 | 6.853183 |
| Base 有效目标数 | 1,813 | 1,813 |
| SFT 有效目标数 | 626 | 626 |
| SFT 完整 Epoch | 32 个样本，1 个拒绝，1,133 个目标 | 32 个样本，1 个拒绝，1,133 个目标 |

Base 和 SFT 的最终验证注入故障后，恢复只执行评测。最终 checkpoint 的 ID、权重和优化器逐位一致。Base 专项还覆盖 CORE 异常、资源缺失、生成失败、进程硬退出、权重状态提交失败、finalize 元数据写入失败和标签写入失败。

独立过拟合实验中，CPU Base CE 从 5.593164 降至 0.196277，SFT 从 3.287860 降至 0.00000993。GPU 分别从 5.592803 降至 0.192016、从 3.733820 降至 0.00000902。两次 Chat CLI 都生成了目标答案“蓝色月亮”，并输出 Assistant End，ID 为 260。上表独立开发和测试指标来自另一份合成数据与训练。

FP64 参考独立计算原生 dense GQA 的 RoPE、QK Norm、隔离因果 Attention、SwiGLU、残差和输出。逐 Token Loss、掩码、全局目标数和各层梯度通过对照。观察到的最大梯度绝对误差为 `4.470348358154297e-08`。用同一组参考梯度得到逐位一致的参数更新和优化器状态。另由独立 FP64 AdamW 与 Muon 核测试验证更新公式。

单卡 BF16 两步测试同时比较省略 Attention 后端与显式 `auto`，两组均在外部 FA2 缺失时解析到隔离 SDPA。处理 464 个有效目标，Val BPB 为 4.887927，权重和优化器逐位一致。CPU 双进程 Gloo DDP 通过真实 Base 更新、终点验证及所有 rank 恢复状态校验。

## SFT 学习率对照

同一小模型 Base、同一合成数据分别运行 8 步。父 Base 的独立 Val BPB 为 4.740706。结果只代表这组任务与预算，正式默认倍率维持 1。

| 阶段倍率 | 最后一步 SFT CE | SFT Val BPB | Base Val BPB | Assistant End 准确率 | 第八步梯度范数 | 参数变化相对 L2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.1 | 5.514142 | 7.055619 | 4.725834 | 0% | 1.652919 | 0.006094 |
| 0.3 | 5.471327 | 7.009519 | 4.694983 | 50% | 1.660370 | 0.018018 |
| 1.0 | 5.307526 | 6.832577 | 4.575094 | 50% | 1.696633 | 0.058306 |

三组首步 CE 同为 5.544310，首步梯度范数同为 1.848902。独立提示下三组生成都到达长度上限。生成原文在 `sft-lr-compare.json`。

## 证据与范围

原始日志、机器可读 JSON 和 JUnit 位于 `outputs/text_training_audit_main_06b93ed/`。使用其中的 `summary.json` 查阅实际执行与跳过情况。测试批次包含重叠用例。

| 重点回归 | 通过 | 报告 |
| --- | ---: | --- |
| Base、数据、Tokenizer 和数值回归 | 383 | `base_regression_final.xml`，15 跳过 |
| SFT 轨迹、损失、隔离、提前停止及调度 | 68 | `sft_trajectory_final.xml`，1 跳过 |
| Base 终点故障、只恢复评测与双进程发布 | 10 | `base_terminal_final.xml` |
| Checkpoint 选择、发布和故障批次 | 211 | `p0_publication_fixed.xml` |
| CPU/CUDA 预取与 replay | 43 | `prefetch_verified.xml` |
| 显式启用的 SFT 进程回放全文件 | 18 | `sft-trajectory-verified.xml` |
| BF16 稀疏监督、编译梯度和 AdamW 更新 | 6 | `gpu_math.xml` |
| 原始数据至 CPT、SFT、Distill、RLVR、DPO 的真实链路 | 1 | `text-curriculum-verified.xml` |

此环境提供一张 CUDA GPU。多 GPU NCCL、FSDP2、外部 FA2/FA3、FP8 和完整 4.75B Token 训练留待相应硬件、依赖和语料环境验收。默认混合数据以同协议的本地合成 task cache 验证，完整公共语料的扫描时间、重复率和模型能力需要用目标语料测量。

跨阶段曝光审计可以比对指向同一本地数据根的来源，以及字节相同的分片。重编码后缺少可识别来源的历史语料仍需要数据方提供映射。
