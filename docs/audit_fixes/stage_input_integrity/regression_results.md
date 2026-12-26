# 回归与数值验证

## 结果账本

| 执行批次 | 通过 | 失败 | 跳过 | 证据 |
|---|---:|---:|---:|---|
| 修改前第一批新增用例 | 1 | 29 | 0 | red2.log |
| 最终新增用例回放到原始副本 | 1 | 42 | 0 | red-final.xml 和 red-ranks.xml，后者另含一个旧 mRoPE 失败 |
| 最终训练与新增回归 | 313 | 0 | 0 | verified.xml，含新增 43 项 |
| 最终扩展回归 | 233 | 1 | 0 | more3.xml |
| 写回真实本地目录后再跑新增测试 | 43 | 0 | 0 | live.xml，不重复计数 |

最终按 pytest 类名和用例名去重，38 个文件、547 项，546 通过、1 失败、0 跳过。已有测试 503 通过、1 失败。修改前失败数包含错误类型或诊断不符合预期的用例，不等于独立缺陷数。例如旧双进程坏头可能由后面的输入一致性检查挡住，不能据此断言每种旧故障都会完成一次错误更新。

## 可复跑命令

在 WSL 仓库根目录使用本轮环境。输出目录写到临时位置。两个测试组独立执行，第二组预期仍报告原有 mRoPE 异常。

```bash
source ~/.venvs/nanochat-fa2-cu128/bin/activate
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 WANDB_MODE=disabled
export NANOCHAT_4060_PYTHON="$VIRTUAL_ENV/bin/python"
export PYTHONPATH="$PWD:/home/dev/ncaudit.V8vnldxj/deps"
export NANOCHAT_RUN_SFT_TRAJECTORY=1 NANOCHAT_TEST_TEXT_CHAIN=1 NANOCHAT_RUN_PRECISION_MATRIX=1
python -m pytest -q --tb=short --junitxml=/tmp/nanochat-stage-verified.xml tests/test_stage_input_integrity.py tests/test_{stage_training,post_train,stage_prefetch,cycle_gates,continual,online_reward,group_advantages,joint_control,verified_bonus_only,reasoning_search,training_cycle,text_integrity,parallel_stage_routes,training_routes,mid_budget,text_curriculum_smoke,qwen4_teacher,qwen4_official_gate,chat_rl_entry_smoke,optimization_audit_regressions,base_four_step_resume,sft_trajectory,precision_matrix,optimizer_numeric_audit,kv_cache_gpt}.py
python -m pytest -q --tb=short --junitxml=/tmp/nanochat-stage-more.xml tests/test_{stage_graph,text_runtime_guards,training_stability,training_fairness,formal_plan,training_plan,checkpoint_manager,gpu_profiles,engine,d32_preflight,rope_cache,muon_chunk_oracle}.py
```

## 全部新增测试

下列编号为 tests/test_stage_input_integrity.py 中函数定义行，括号为参数化后的用例数。

| 行 | 检查内容 |
|---|---|
| 21、293 | JSONL 中三种 Unicode 分隔符、原始哈希、重复字段及坏记录行号（4） |
| 40、47、58 | 权重重复、起始步重复、NaN、数值溢出、合法顺序与哈希、持续配置重复（6） |
| 70 | 权重 NaN、Inf、形状、类型以及偏置 NaN、负无穷、布尔值和溢出（8） |
| 79、89 | 原始打分异常与过程头中间溢出（5） |
| 114 | 真实阶段入口的极小学习率、末端下溢、CPU 主权重、重试、重复键、坏头、宽度错误、动态异常分数（8） |
| 174 | 旧 post_train 余弦末端下溢（1） |
| 190 | 双进程单侧坏偏置、缺字段、普通和高级奖励故障（4） |
| 259、277、286、300 | 教师源文件往返、清单重复、四种不完整阶段和在线偏好打分溢出（7） |

WSL 内真实启动两个 CPU/Gloo 进程，设置 120 秒超时。坏分数由测试注入，使用真实模型和训练入口、固定生成回复，教师服务由本地模拟响应替代。单进程异常用例还比较源权重文件原始字节。多进程断言验证两端错误标记、没有调用 AdamW.step 和没有新模型或元数据。

## 数值和恢复

- 自建微型 CPT 探针为 1 层、宽度 32、长度 32、FP32、SDPA、每步两个微批，共 160 个监督 token。连续四步和第二步请求停止后从 step 2 恢复，保持总步数为 4。相同设备内比较每步两次损失、样本顺序、裁剪后梯度、参数、优化器和学习率。最终比较 RNG、曝光计数、stage_training 和 stage_resume。CPU 与 CUDA 上修复前后、连续与恢复均相等。
- 依次使用 1e-5、7e-6、4.000000000000001e-6、1e-6。CPU 最终验证 loss 为 5.587190628051758，CUDA 为 5.587191104888916。未要求跨设备逐位相同。每个设备六次进程级对照的轨迹摘要相同，CPU 前缀 276111cddefc，CUDA 前缀 ea8c47a72090。通过同一临时目标路径重跑，完整元数据仍有独立发布的 checkpoint_id、checkpoint_manifest、checkpoint_saved_wall_time 三项差异。
- tests/test_base_four_step_resume.py:94–142 另行比较 BASE 的数据游标、监督数、调度、参数、状态、随机源和最终验证。tests/test_sft_trajectory.py:102 覆盖中断恢复。tests/test_precision_matrix.py:211–225 覆盖 CPU FP32、CUDA FP32/BF16 损失、生成和恢复。文本链使用 tests/test_text_curriculum_smoke.py:17，CPT、两种蒸馏和 DPO 写出及重载由 tests/test_stage_training.py:30 覆盖。
- 全部 19 个新增或变更 Python 文件编译通过，写回后文件逐个 SHA256 相等。限定文件的 git diff --check 使用 cr-at-eol 通过。Ruff 0.16.3 在所选规则下前后均有 18 条提示，去掉行列偏移后相同，未声称静态检查全绿。

## 九类历史风险

| 类别 | 本轮证据和边界 |
|---|---|
| 4.1 CUDA 与生命周期 | stage_graph、stage_prefetch、GPU 精度矩阵通过。未跑多卡异步压力测试 |
| 4.2 数值稳定性 | 下溢与坏分数故障注入、optimizer_numeric_audit、最终快照 Muon 对照通过。未证明任意非零更新可写回 |
| 4.3 训练正确性 | 文本链、MID 预算、CPT、SFT、RLVR、蒸馏、DPO 和持续学习通过，未做长期收敛评估 |
| 4.4 采样和上下文 | engine、阶段配比、在线回复通过。Top-K 并列语义未变 |
| 4.5 KV 和注意力 | kv_cache_gpt 通过。rope_cache 的 mRoPE 用例失败，未进入前向计算 |
| 4.6 检查点与恢复 | checkpoint_manager、BASE 四步、CPT 和 SFT 轨迹通过。未验证所有历史产物 |
| 4.7 管线与 tokenizer | 原文到偏好训练、JSONL、教师包和计划解析通过。按要求排除泄漏专项 |
| 4.8 分布式和优化器 | Gloo 两进程错误与正常路径、并行 CPT 通过。未验证 NCCL 多卡 |
| 4.9 性能和代码质量 | 另见性能报告。发现 JSONL 读取代价，静态规则未新增告警 |
