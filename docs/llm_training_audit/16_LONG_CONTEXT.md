# 长上下文双路线

A 路线从 BASE 指定序列长度，原生 MHA/GQA 通过 --position 传 RoPEConfig，例如 '{"mode":"hprope","base":1000000,"partial_rotary_factor":0.5}'。默认 native 基数 100000。对照固定数据量和有效批，依次改变全维或部分旋转、基数、linear、ntk、yarn。geometry 配置有架构限制，不能推断所有 DSA、MLA、GDN、混合路线均可互换。参考 [YaRN](https://arxiv.org/abs/2309.00071) 的频率分段扩展，需验证训练、分块预填和逐步解码位置一致。

B 路线从短 BASE 经 cpt_train 扩展，检查 context_extension、--extend-context-to、位置缩放、overlap 和 windows 的监督标签。正式计划 2048 → 4096。新增预算下，单靠回放产生整窗不能证明主数据达到目标。单个整窗依然不足以证明足够的长序列比例，需增加长度直方图和域内最低有效量。

|目标|本次证据|
|---|---|
|2K、4K|计划解析 PASS，实际能力 NOT VERIFIED|
|8K、12288、32K、64K、128K|需逐后端检查位置上限、KV 与索引资源、轨迹和实样，NOT VERIFIED|
|256K、512K、1M|需要内存、分布式与真实长样本验证，NOT VERIFIED|

CPU 实跑仅 64 → 128。eval/context_curriculum、context_probes、context_eval 和 strict 的 RULER / LongBench 为入口。验收按长度与首中尾位置交叉，分别看单针、多针、中部损失、跨段实体、跨文档问答、多跳、摘要、长对话、抗干扰、状态更新和短题保持。--context-checks 可加入晋级，基准取已通过任务的历史最佳。缓存分配成功不能证明这些能力。
