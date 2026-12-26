# 表二　保留项目与依据

A 为有证据的正向优化，B 为正确性保护，C 为条件收益。下表中的 ON 仅代表对应入口。测试名称可在 [回归记录](regression_results.md) 与原始 XML 中查找。

|类|项目与调用点|实测或保护目的|默认|设备与模型|依据|
|---|---|---|---|---|---|
|B|nanochat/optim.py，_prepare_muon、_scale_muon、_apply_muon|主计算精度及固定归约路径，保留原容差|ON|CPU、CUDA，Muon 矩阵|test_muon_chunk_oracle、test_d32_preflight|
|C|MuonAdamW._compute_muon|D32 chunk 4 节省约 6.38 GiB 分配、18.06 GiB 预留|0，按需试验 4|单卡 Muon|本轮 A800 两步、恢复测试|
|B|test_muon_chunk_oracle、独立 FP64 参考|阻止两臂同错|测试执行|CPU、CUDA 数值验证|SVD、FP32、BF16 和私有工作区对照|
|A|training_routes/admission.py 的 parse_training_json|严格解码器复用，历史中文读取 +107.81%|ON|CPU 数据管线，JSONL|[读取实验](../audit_fixes/training_integrity_02/README.md)|
|B|admission.read_jsonl_snapshot 与配置读入|只按物理行划分，拒绝嵌套重复键、非有限数，保持快照指纹|ON|训练、评测、配置|Unicode、并发、配置专项|
|B|model_config.py、gpt.py，RoPE 接口|旧字段兼容，普通、Partial、High Base、YaRN 保持独立|普通文本不启用 mRoPE|位置编码适用模型|test_rope_cache 及配置测试|
|B|training_routes/decay.py、training_cli.py|拒绝非零值消失及危险 FP32 系数，保留显式冻结|ON|BASE、SFT、阶段训练|训练完整性、极值、调度与恢复|
|B|training_routes/update_watch.py|首步、过小学习率入口及每 128 步采样参数写入|ON，诊断告警|AdamW、Muon 训练入口|非零梯度和静默零更新测试|
|B|chat_rl、RLVR、奖励聚合|非有限奖励和无效组不得导致错误更新|对应阶段 ON|强化学习|奖励、分布式和异常路径测试|
|B|checkpoint_manager.py、training_cycle.py|清单、绑定、原子发布、完整性、候选资格与恢复|ON|CPU、GPU，各训练阶段|显式重载、失败权重过滤及轨迹测试|
|B|BASE 有效目标计数、SFT mask、优化器有限性检查|零监督、异常梯度或状态不得被正常更新掩盖|ON|各模型|梯度、参数、优化器及异常回归|
|B|runs/ampere.sh → launch_text → formal_plan → training_cycle → base_train|公共 SM80 配方，型号与设备约束单独检查|ON|A100、A800|Shell 计划、GPU Profile、D32 日志|
|B|data/zh_skills/build.py、prompt_io.py、free.py|保留阶段语料、分词和逐字评分，推理只用题面|独立入口|纯文字 GPT|93 项专项和重新生成|
|C|精度、SDPA、DSA、稀疏监督、预取、重计算、KV Cache|按架构、上下文和工作负载选择|见计划|受支持模型及设备|主测试、注意力前后向、恢复与实际调用|
|B|历史回归与独立真值|数值、稳定性、配置和真实入口防复发|保留|所有测试环境|没有删除测试或放宽阈值|

历史四步 CPT 的 CPU 与 RTX 4060 Ti 配对速度分别为 −1.01% 和 +0.74%。读取收益不能换算成端到端收益。当前 A800 的 LCCC 数据为 Parquet，不衡量 JSONL 解码器。更新监测为有界采样，无法证明所有元素每步变化。分块不另建不同尺寸的数学实现。

