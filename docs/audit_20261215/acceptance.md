# 审计阶段验收

WSL Linux 下运行项目 .venv。三组现有测试有重叠，不能相加为唯一用例数。工作树并发变化，结果对应各自运行时点，未对最后一个哈希集合重跑整套。

|pytest 范围，均为 tests/test_*.py|通过|跳过|耗时|
|---|---:|---:|---:|
|tokenizer、chat_protocol、kv_cache_gpt、engine、checkpoint_manager、training_config、embedding_precision_optimizer、precision_policy、document_boundaries、sparse_lm_head、chat_sft_core、dataloader_resume、base_signal_resume、sft_trajectory|367|1|233.51 s|
|tok_train_provenance、dataloader_resume、optimizer_gradient_policy、sft_answer_span、checkpoint_faults、loss_eval、attention_fallback|121|15|129.51 s|
|开启 NANOCHAT_RUN_SFT_TRAJECTORY=1 后跑 sft_trajectory、embedding_precision_optimizer、chat_sft_core|28|0|175.93 s|

前两组排除 slow。Base 两步连续与一步后恢复对比涵盖权重、优化器、学习率、动量、预取数据、逐步有效目标与损失和。SFT 两步进程恢复对比权重、优化器、各 rank 状态、进度和滑动损失，另测完整轮次末尾恢复。未单独比较 SFT 每个原始损失值。故障测试覆盖磁盘空间、并发发布和缺失分片等场景，跳过项不计入验证。

独立审计用例 test_audit.py 最后复跑 4 通过、3 失败，均见 warmup.txt。有限轮次缓存重用和计数通过，失败均来自同一预热缺陷。独立探针 probe.py 另覆盖 BF16 训练、掩码、梯度、分组、保存恢复、KV 和上下文边界。metrics.json 的 ms 顺序为构批与清梯度、前向、反向、更新、总时间。empty_vocab 使用含空格的样本。epoch 字段为旧分母公式的算例。

未完成正式语料收敛、完整仓库所有测试、持续多卡训练、全量去重和生产负载对照。未修改生产代码，故不声明修复验收或性能提升。修复须按任务书确认后实施。
