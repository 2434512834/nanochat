# DSA Base 正式训练性能审计

## 配置恢复

截至本次本地检索，2048、4096 正式运行均缺少可溯源的启动记录、每步 token 数、数据指纹及文档隔离设置。检索范围包括仓库运行脚本、outputs 的日志与 checkpoint 元数据、运行清单、数据库文件及本地 Git 分支历史。outputs、runs 中未定位到可关联的 SQLite 记录。已找到的 DSA Base 日志记录 512 长度、6 步；另有 paired-posttrain 索引实验元数据。它们均不足以确认目标运行。目标字段逐项标为 UNKNOWN，当前数据分片 SHA256 单列，不追认为历史数据指纹。

已核实的 smoke 命令由 outputs/local_attention_ab/base_smoke.py 构造，使用 scripts.base_train、data/base、4 层、宽 512、8 查询头和 KV 头、BF16、microbatch 2、全局每步 1024 token、累积 1 次、Top-K 128、关闭文档隔离。词表在临时运行目录生成；checkpoint 已随该目录清理。完整参数及日志见原启动脚本和 outputs/local_attention_ab/base_dsa.log。

## 路径判定

按附件给定示例，启用整段后端且其余守卫成立时，2048 整段执行，4096 按 32 个查询分为 128 块。容量上限是元素计数条件，字节开销随 dtype 而变。2048 的整段 SDPA 使用完整键轴；4096 的 SDPA 键轴最多 128，短前缀更短。4096 普通训练分支在反向重算选择及 gather 后的注意力。形状和专项内核条件详见分长度 JSON。真实运行的分支及 CUDA 内核均未观测。

## 瓶颈和后续验收

当前不能给出真实整步 SDPA 反向、Gather、Top-K 或 Mask 占比，也不能排序前三个优化位置。优先采样的三个区域为整段 SDPA 反向、分块选择与重算、K/V gather 与梯度累加。正式配置恢复后，在相同样本、权重、可见性和有效 token 数下，使用真实 Base 入口，分别记录预热后无 profiler 的同步整步中位数、tokens/s、allocated/reserved，以及独立 profiler 运行的调用次数与 CUDA 时间。拆分索引投影、评分、稳定选择、掩码、前反向及优化器；融合内核单列，重算与其子算子不重复累计。CPU launch、GPU 活动累计与设备区间分别报告。只有成对整步测量才用于评估收益。

候选改动须在两种长度比较输出、Q/K/V 和索引器梯度、参数更新及 32 步真实数据 loss；检查并列 Top-K、短文档、跨文档隔离及 checkpoint 恢复后下一步。当前没有正式测量依据支持开发专用 Triton 内核。实验未启动，待取得目标运行的原始 manifest 或启动命令与关联数据配置。

[机器可读配置与环境](../outputs/dsa_formal_audit/formal_config.json) · [2048 条件分析](../outputs/dsa_formal_audit/path_2048.json) · [4096 条件分析](../outputs/dsa_formal_audit/path_4096.json)
