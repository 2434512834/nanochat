# 检查点恢复开发记录

## 基线和范围

起始分支为 main，HEAD 为 be9264deabaccfeaafb5610293af0e566ef69fda，与用户指定版本一致。开始时已有 11 个受跟踪文件的改动和未跟踪的实验、备份及输出。开发期间其他工作将 main 推进至 5669ed5，SFT 入口同时增加了独立的父模型标签。按现有入口衔接这些变化，未改写历史检查点或实验数据。

训练入口通过 save_checkpoint 原子发布权重、各 rank 优化器和元数据，再调用 publish_checkpoint_labels。恢复、campaign、训练运维和保留计划通过 _verify_candidate_checkpoint 评估候选。仅加载权重、推理和评测继续使用模型选择路径。运行环境、实际数据和模型参数的匹配仍由各训练入口在加载时核对。

## 修改摘要和待验收项

| 编号 | 级别 | 代码位置与修改原因 | 待执行的回归 |
|---|---|---|---|
| 1 | P0 | nanochat/exposure_audit.py 的 rewind 和 record_step 改用逻辑前缀。scripts/base_train.py 汇总各 rank 预检结果，同目录发现更新的已发布元数据即拒绝旧步，避免提前删除记录 | 旧步失败后最新步可恢复、相同尾部重放、冲突和断档、多 rank 失败 |
| 2 | P0 | scripts/base_train.py 向 nanochat/checkpoint_manager.py 的 finalize_base_checkpoint 提交补验后的完整 monitor_state。复用 nanochat/training_ops/health.py 的快照校验，和指标、RNG 同一次原子替换 | 连续 4 步与两次中断逐步比较 LR、降幅次数、优化器和权重，注入写入失败 |
| 3 | P0 | scripts/chat_sft.py 的 save_sft_boundary 与首次训练窗口共用按 rank 生成的随机状态 | Dropout 0.2 从第 0 步及第 1 步恢复，逐项比较损失、随机流和最终参数 |
| 4 | P1 | SFT 从加载结果取得自动标签，续训沿用选定目录，保留显式输出标签与独立父模型选择 | 自定义目录名、显式父模型与输出标签、离线恢复 |
| 5 | P1 | nanochat/checkpoint_manager.py 的 _verify_resume_metadata 和 nanochat/checkpoint_resume.py 按阶段检查调度、游标、RNG、精度、监控和优化器分片 | 逐字段损坏后可回退，模型用途仍可加载，阶段契约和分片 rank 错误，FP16 缺失 GradScaler |
| 6 | P1 | scripts/chat_rl.py 将 final 发布移至终评及本地收尾成功后，scripts/rl_audit.py 要求完成标签匹配 | 无信号达限、信号退出、终评或清理失败、终评重试 |
| 7 | P2 | BASE 无最低 BPB 时保存 null。检查点发布和补验写入严格 JSON，nanochat/checkpoint_retention.py 读取旧 BASE 未验证记录时识别原字段的 Infinity | 跨目录保留计划、旧文件只读、其他非有限数拒绝 |
| 8 | P2 | RL 首次记录实际加载的检查点 ID，续训保留初始来源并记录直接父检查点 | 上游已有来源字段时首次启动及多次续训的来源链 |

回归用例和夹具分布在 tests/test_exposure_audit.py、test_base_signal_resume.py、test_sft_trajectory.py、test_checkpoint_manager.py、test_checkpoint_faults.py、test_training_resource_ops.py、test_chat_rl_checkpoint.py 和 test_chat_rl_entry_smoke.py。

## 兼容性与风险

- 旧 SFT 第 0 步随机状态及旧 RL 错误来源不能仅凭保存值可靠重建。已经补验但漏存的历史监控决策也不会自动重算。
- 曝光审计的旧步保护以目录中的更高步元数据为界。存在更高步损坏元数据时应先保留证据并处理该边界。冲突的回放会报错。
- 精确续训的候选条件收紧，训练状态不全的文件可能只适合模型加载。内存映射检查每个优化器分片可能增加选择与发布耗时。

## 验收记录

按用户最后要求，仅开发。未执行静态检查、测试、训练、恢复实验或性能基准。测试命令无，执行 0 项，通过、失败和跳过均无实测结果。仓库声明 Python 3.10 及 PyTorch 2.9.1，实际 WSL、PyTorch、GPU 和 CUDA 版本未确认。用户此前的结果属于修改前基线。

| 历史风险 | 关联及后续检查 | 结果 |
|---|---|---|
| CUDA 与异步生命周期 | 未改变流和缓冲区实现，仍需比对 CUDA RNG、预取批次及中断重放 | 未验证 |
| 数值稳定性 | 对照 FP32、FP16、BF16 的 Loss、梯度、梯度范数及参数更新 | 未验证 |
| 训练正确性 | 对照 LR、优化器、GradScaler、零监督窗口及实际更新次数 | 未验证 |
| 采样和生成 | 生成算法未改，RL 采样游标与随机流需重放 | 未验证 |
| KV Cache | 未修改缓存、注意力或推理引擎，不涉及缓存专项实现 | 未验证 |
| 检查点恢复 | 中断、重复恢复、损坏回退、原子写入和标签一致性 | 未验证 |
| 数据与分词器 | 游标、装箱、审计前缀、数据签名和分词器绑定 | 未验证 |
| 分布式与优化器 | Gloo、NCCL 多 rank 的错误传播、分片与发布顺序 | 未验证 |
| 性能及代码质量 | 静态检查及相同配置下的吞吐量、峰值显存、运行时间和选择耗时 A/B | 未验证 |

**验收状态为 BLOCKED**，关键回归和真实入口验收尚未执行。
