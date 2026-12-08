# 修复日志

- data/base/prepare_base_dialogue.py、data/sft/prepare_dialogue_sft.py、scripts/evaluation/sft_human_review.py、scripts/tokenizer/reuse_tokenizer.py 共用排他目录发布。
- nanochat/post_training/sft_records.py 对不合法的 truncation 统一抛出 ValueError。
- nanochat/pipeline/config.py 在图验证时拒绝产物使用 work 根目录或互为父子路径。
- 测试位于 tests/data/test_dialogue_cleaner_consistency.py 和 tests/training/test_pipeline.py。
- 训练目标、模型结构、已有权重、已有 checkpoint 和原始语料未修改。
