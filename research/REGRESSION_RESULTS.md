# 本轮验收记录

**2122 个不同测试通过，1 项因组合不适用跳过。正式训练与模型发布未通过。** 结果来自 WSL Linux 多个隔离进程和环境，按 JUnit 的 classname 与 name 去重。[统计与源码指纹](benchmarks/regression_v1.json) 有每组摘要、重叠数和 XML 指纹。原始 XML 在本机 outputs/research_v1 下。过往审计统计不相加。

|范围|结果|备注|
|---|---|---|
|主环境 end0、end1|1115 + 949 通过，1 + 8 跳过|195 个测试文件，互斥两组。包含真实四步与 2+2、SFT 轨迹、精度矩阵、课程全链、故障、GPU、数据和新入口|
|FLA 可用环境重跑 test_full_sequence|15 通过|7 条与主环境重叠，补齐 8 条|
|临时仓库夹具、图像与 Agent 相关测试|15 通过|隔离的测试样例。没有检查本地版本历史或线上项目|
|Qwen 本地集成|26 通过|专用 qvenv、离线 Qwen3-0.6B，22 个警告。与 Qwen4 教师质量验证分开|
|历史 docs 测试、研究目录校验|7 + 2 通过|单独收集避免两个同名模块冲突|
|2.5.1 兼容回归|17 通过。补测最终启动器、兼容与精确去重 30 通过|与主套件重叠，不另加。物理设备为 4060 Ti|
|剩余跳过|1|test_backward_gradients_match 的 FA3 GQA FP16 padded head 组合，当前选择策略只给 BF16 使用 FA3|

实际使用 Python 3.12、Linux 文件系统内容快照和独立 NANOCHAT_BASE_DIR。两个主组以 pytest 文件清单分配，先后运行的测试在临时目录写入状态。核心复现命令如下，依赖需提前准备，测试目录用全新的临时路径。

```bash
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled
export NANOCHAT_RUN_SFT_TRAJECTORY=1 NANOCHAT_RUN_PRECISION_MATRIX=1
export NANOCHAT_RUN_CAMPAIGN_SMOKE=1 NANOCHAT_TEST_TEXT_CHAIN=1 NANOCHAT_TEST_FA3_RELOAD=1
python -m pytest -q -ra -p no:cacheprovider tests data/tests data/data_auditor/tests --ignore=tests/test_qwen_live.py
python -m pytest -q -p no:cacheprovider docs/audit_20261215/test_audit.py
python -m pytest -q -p no:cacheprovider tests/test_launch_3090.py tests/test_torch25_training.py tests/test_prepare_exact_view.py
python -m scripts.research_progress --check
```

Qwen 组首次误用缺少 safetensors 和 Transformers 的解释器，产生 3 失败与 23 环境错误，切换已有 qvenv 完整重跑。FLA 使用独立模块目录。主环境有 TF32 性能提示，不改变容差。运行中首次解析 GQA 探针暴露维度广播错误，修复后补齐 Q、K、V 任一断梯度的注入测试。2.5.1 首轮真实 BASE 在无参 Dynamo 回调和 eager 标量重载失败，修复后两条路径各 20 步成功。一次试验在修改源文件时被归档校验拒绝，使用新目录重跑。

## 防复发范围

1. CUDA 生命周期用预取、状态与图重放测试，未覆盖所有设备和 stream 交错。
2. 数值稳定性包括非有限值、梯度平方、混合精度和小更新。实测 d6 模型文件 43 个张量和优化器文件 22 个张量均为 FP32，不能外推任意配置。
3. BASE、MID、SFT、蒸馏、RLVR、DPO 在微型离线链完成训练路径。正式能力门禁仍拒绝晋级。
4. 生成采样与上下文越界沿用现有测试。未测长期在线负载。
5. KV、注意力和推理覆盖多后端、QKV 解析梯度、长短前缀与 12K 分块。数值误差不等同于任务准确率。
6. CPU BASE 真实进程连续 4 步与 2+2 每步检查模型、优化器、调度、RNG、取批位置、损失与最终参数。GPU 另看 [重放表](BENCHMARK_RESULTS.md)。未模拟物理断电。
7. 数据验证覆盖标签、断点重放、分片时序替换、真实 73 片、留出题注入和两个词表。模型选择前仍需进一步检查语义污染和社会偏差。
8. 单进程、CPU 分布式与优化器测试通过，不推断跨节点 NCCL 或云卡状态一致。
9. 性能用固定预算多轮数据，未凭最高吞吐更换优化器。全量去重冷建与缓存仅为一次时长。未作无凭据的死代码删除。

所有厂商硬件结论以 [实际实验与限制](OPTIMIZATION_LOG.md) 为准。当前资料支持继续小规模研究。尚无独立的正式安全对齐、全规模训练、所有开源项目深审或可发布模型证据。
