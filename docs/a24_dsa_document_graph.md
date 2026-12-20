# A24 DSA 独立文档隔离与 CUDA Graph

**CONDITIONAL。** RTX 4060 Ti 上，现有 DSA chunked 路径可以在保留独立文档边界时捕获前反向。证据限于 BF16 小模型和外层手动 Graph。正式 32 层 Base 的准入、编译结合、正确性与性能仍未通过验收，正式配置不变。

## 生产调用链与准确阻断条件

1. Best Fit packing 将每段编号写入 `document_buffer`，padding 使用 -1，并把跨边界 next-token target 置为忽略值。数据加载器产出设备上的 B×T 整型 `document_ids`。Base 的 `next_train_batch` 将它交给模型或 `graph_step`。[数据生成](../nanochat/dataloader.py#L1391) · [Base 转发](../scripts/base_train.py#L1788)
2. GPT 将行首及 ID 变化变为 `starts`。SDPA 路径累计边界生成段号，因此重复出现的 ID 也不能连接隔开的两段。短序列生成布尔掩码，超过 512 时返回段号元组，按层窗口传给 Attention。文档位置重置与边界 Smear 是独立的模型逻辑。DSA 的生产后端绑定为 SDPA。[GPT](../nanochat/gpt.py#L653) · [掩码构造](../nanochat/flash_attention.py#L285) · [后端绑定](../nanochat/gpt.py#L220)
3. DSA 对每个静态查询块叠加因果、窗口及同段限制，并在稳定排序前将不可见分数设为负无穷。有效 Top-K 不跨段。当前文档可见键少于 K 时，固定宽度输出仍可包含跨段或未来位置的填充索引。chunked gather 会物理读这些 K/V，随后的非有限分数掩码阻止这些槽参与 softmax。分差裁剪在选择后生效，直通梯度通过有效 score bias 传播。[选择](../nanochat/attention/dsa.py#L46) · [稳定排序](../nanochat/attention/selection.py#L6) · [KV 收集](../nanochat/attention/dsa.py#L101) · [块内可见性](../nanochat/attention/dsa.py#L157)
4. Base 当前在捕获之前即拒绝独立文档 DSA，条件是混合注意力启用且独立文档开启，或缺少全序列后端。显式联合编译设置随即报错。故 A23 的阻断是准入规则，未观察到该配置在 CUDA capture 中报错。[准入规则](../nanochat/gpu_profiles/graph.py#L22) · [Base 联合路径](../scripts/base_train.py#L875)
5. 普通 chunked DSA 的 Python 循环边界与 key 前缀宽度随静态形状和块位置变化，不随文档内容变化。Graph wrapper 为 token、label、文档 ID、输出和梯度维持静态储存，replay 前复制新输入。真实的动态形状风险包括 FA2 紧凑 offsets 的 `nonzero`，以及可选 DSA index refresh 的 `nonzero` 和布尔索引。FA2 wrapper 在图外准备 offsets；本轮 SDPA 无此依赖。DSA 默认测试未启用 refresh。块重算也需避免在捕获内读取 CUDA RNG 状态。[静态缓冲](../nanochat/gpu_profiles/graph.py#L69) · [动态 refresh](../nanochat/attention/dsa.py#L79) · [重算](../nanochat/training_routes/recompute.py)

## 三种方案

| 方案 | 语义与反向 | 复杂度与 2048/4096 | Graph 适配 |
|---|---|---|---|
| A 固定形状 Document Mask | 必须在选择前屏蔽，保留稳定同分顺序、score gap 与直通梯度。 | 完整单份布尔矩阵每样本约 4/16 MiB，不含各窗口副本、分数和反向。扫描仍为二次。短序列探针使用现有完整掩码。 | 固定形状可捕获，长序列完整矩阵版本未单独运行。 |
| B Block-diagonal | 可将选择和注意力限制在文档内，需要保持位置映射、窗口、padding、同分次序和 gradient scatter。 | 理想评分扫描为各段长度平方和；最长段接近 T 时退化为二次，按桶 padding 会增加开销。 | 输入相关段数、长度及 kernel grid 需要固定容量或图外准备；独立候选未运行。 |
| C 固定形状选择、收集和注意力 | 采用现有 chunked DSA，段号比较按块生成，保留原始选择与 backward。若要将无效槽映射到同段哨兵，仍须验证梯度和非法值行为。 | 每块评分/掩码随块宽和 key 前缀增长，合计扫描二次，排序另计；临时收集随 chunk×K×KV 宽度增长。2048/4096 探针使用段号元组，避免全长掩码常驻。 | 本轮证实静态 replay，未加入新 kernel，也未启用全序列优化。 |

## 实测与门禁

WSL、BF16、双层宽 64、K=8、SGD 图外。普通 eager 与 Graph 使用同一 SDPA chunked 算法及初始权重。每步改变 Token 与边界位置。三种长度各执行 8 次更新，其中 5 次 replay，零回退。记录的 Loss、参数梯度及更新后参数最大绝对差均为零。额外在 eager 下仅修改文档 A 的全部 Token，文档 B 的 logits 最大绝对差为零。[272](../outputs/a24_dsa_documents/raw.jsonl) · [2048](../outputs/a24_dsa_documents/raw-2048.jsonl) · [4096](../outputs/a24_dsa_documents/raw-4096.jsonl)

逐层 hidden states、Graph logits、逐元素 Top-K 和 KV 中间量对照为 NOT_RUN。正式 32 层模型、生产优化器、`torch.compile` 联合捕获、正式 checkpoint、全部性能指标均为 NOT_RUN。探针不经过 Base 准入，也没有推断正式配置吞吐。当前结论仅覆盖探针配置，正式启用仍阻断。后续应先验证正式编译路径的这些中间量与更新，再启动性能验收。

## 复现与回滚

```bash
export PYTHONPATH=.:$HOME/.venvs/nanochat-fla-0.6.2
for n in 272 2048 4096; do
    ~/.venvs/nanochat-fa2-cu128/bin/python outputs/a24_dsa_documents/probe.py "$n"
done
```

新增本报告与输出目录内的实验脚本、配置和原始日志。移除这些审计文件即可回滚，无生产代码或 checkpoint 变更。[实验配置](../outputs/a24_dsa_documents/config.yaml) · [探针源码](../outputs/a24_dsa_documents/probe.py)
