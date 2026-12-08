# 修复记录

- `nanochat/data_loaders/dataloader.py` 在覆盖 pinned CPU staging 区前验证上一次 DMA 已完成。把 consumer CUDA stream 记录到队列 clone，避免 CUDA allocator 在另一 stream 尚需读取时复用。
- `scripts/evaluation/dialogue_eval.py` 共享生成边界语义，拒绝在递归输入目录中写报告，并记录实际 checkpoint、数据指纹和设置。
- `tests/training/test_base_packing.py` 两个 CUDA 回归验证不同 stream 消费和连续取批。
- `tests/evaluation/test_dialogue_eval_contract.py` 验证仅剩最后 logits 的生成、报告身份与输出目录保护。

模型权重格式、数据格式与 tokenizer 契约均沿用当前实现。评测报告新增字段，已有字段可继续读取。
