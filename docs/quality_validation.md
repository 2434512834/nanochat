# 训练、蒸馏与文字任务回归

## 基线和计划

基线为 main 与 origin/main 的 b694536219f6bd20b65bc541037a6080f365a6e1 加现有未提交修改和上轮精简。保留既有工作、权重和报告。沿用上轮审计规范及调用链清单。云端使用独立副本 quality.y0IM2uZZ/src，Ubuntu 22.04、A800 80GB 单卡、Python 3.11.10、Torch 2.9.1+cu128。修改前核对 12 个主要调用链文件的 SHA256 前 16 位。

1. distill_train/CPT → stage_train → objective、TeacherMixture、KD → 加权累积与验证。避免无监督窗口、零权重支路的非有限值污染和无效词表投影。核对掩码、梯度、优化器与恢复契约。
2. rank_replies → rank → score_pairs → GPT 与 KVCache。实验性请求内前缀复用，核对最后一个提示词、结束符、长度、缓存隔离和精度，拒绝不支持的输入。交替测速决定是否保留。
3. reasoning_search → search → 验证与重写。只反馈公开错误类型，检查预算、错误共识与改对改错数。paired_eval → 采集与配对评分。核对终止事件、协议、同题增退及分题族回退，防止总分掩盖退化。
4. 在云端跑真实蒸馏、推理及小型评测，比较精度、耗时、显存。单卡短测不能证明长期泛化或多卡正确性。
