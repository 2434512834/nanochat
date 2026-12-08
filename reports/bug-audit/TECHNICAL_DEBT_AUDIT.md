# 代码演进和技术债

PASS（本轮变更）。常规 Engine 和 continuous_batching 均调用 sample_next_token。原先全词表与窄 Top-K 分支分别维护 nucleus 逻辑，Top-K=1 又落入不同路径。现复用同一 nucleus 过滤和采样概率计算，窄候选评分保持局部张量。temperature=0 的 argmax 与返回 logp 的约束保留。

保留现有数据契约和训练入口。旧版 tokenizer/checkpoint 路径和其他兼容层在本轮无删除。后续清理需要先核对真实 CLI、训练输出继承、离线导出调用和现有用例。整仓死代码检测和依赖裁剪为 NOT TESTED。
