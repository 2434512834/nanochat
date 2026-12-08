# 已确认缺陷

| ID / 严重度 | 位置与根因 | 最小复现及修复 |
| --- | --- | --- |
| BA-01 / P0 | `nanochat/data_loaders/dataloader.py:955` 的 `tokenizing_distributed_data_loader_with_state_bos_bestfit` 在非阻塞 H2D 后立即复用 pinned 源 | 在 producer stream 延迟 CUDA 操作并连续取两批，第一批应为输入 `[99,1,2]`、目标 `[1,2,3]`，旧代码实际读到第二批 `[99,3,4]`、`[-1,4,5]`。修复前后使用同一份复现。以 CUDA event 约束 CPU 复用 |
| BA-05 / P0 | `nanochat/data_loaders/dataloader.py:288` 的 `AsyncPrefetchIterator.__next__` 只保证了生产完成顺序。CUDA allocator 可能在消费者尚未读取时复用已经释放的张量 | 在独立 consumer stream 延迟读取，旧版本在读取仍挂起时复用同一地址，读到替换值 17。新版本记录 consumer stream，地址未被提前复用，读到正确值 3。 |
| BA-02 / P1 | `scripts/evaluation/dialogue_eval.py:55` 的 `generate_dialogue` 少计算最后一枚由已有 logits 采样的 token，影响 SFT 对照等共享入口 | 长度等于模型 context 的 prompt 请求一枚 token，旧代码返回 `context_limit`。修复后按 Engine 的 `context - prompt + 1` 生成并计分 |
| BA-03 / P1 | `scripts/evaluation/dialogue_eval.py:108` 只检查输出文件与输入路径相等，目录输入会在后续运行把自身 JSON 报告当成数据 | 运行目录输入并把结果指定为该目录的 `.json`。报告会进入下一次递归读取。现在解析路径后在加载模型前拒绝向输入树写入 |
| BA-04 / P1 | `scripts/evaluation/dialogue_eval.py:140` 的旧报告缺少实际 checkpoint SHA、已消费数据的身份和可核验的生成配置。相同标签和步数不足以判定实验一致 | 旧 JSON 无法通过 `load_report_with_attestation`。报告现在附实际 resolved checkpoint、受监督样本顺序的指纹、seed、解码预算和上下文，保留已有字段 |

回归风险集中在 CUDA 缓冲区复用、生成边界使用和报告读取。新测试见 `tests/training/test_base_packing.py`、`tests/evaluation/test_dialogue_eval_contract.py`，另有 LCCC-base 同步/异步训练恢复对照和全量测试。
