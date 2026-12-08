# 补充模型审计

基线为本地 `1bd8e53` 加上一轮审计工作树。同一台 RTX 5060 Ti 服务器复用已校验的 LCCC-base，环境为 Python 3.11.12、PyTorch 2.9.1+cu128 和 Liger 0.8.0。本报告保留上一轮 T01–T20，记录本轮独立复现和覆盖边界。

## 已修复与验证

| 缺陷或契约偏差 | 复现 | 修复 |
| --- | --- | --- |
| Liger 逐 token 加权 backward | 相同 FP32 CUDA 输入，native 与 Liger 的 loss 均为 9.120158。hidden 梯度最大差 1.171235，LM Head weight 最大差 0.947279 | Liger 仅执行未加权的标量 sum/mean。加权及 unreduced 输出使用 native chunked CE，保留正确的 VJP 和分块内存。Fused 路径在选中有效行后才做 RMSNorm。相同复现的两种梯度最大差均为 0 |
| Paged KV 的 COW 回滚 | prepare 后淘汰最后一个旧页外部引用，abort 抛出 `cannot retain free page`，旧页还可能被重新分配 | 事务持有旧页直到 commit。abort 只释放事务新取得的页。测试覆盖淘汰后 commit/abort、旧内容、引用计数和回收 |
| SFT 平铺字段冲突 | `prompt`/ `question` 和 `completion`/ `answer` 有不同内容时，旧代码保留第一组 | 四组字段复用同一冲突解析。相等别名可用，冲突附字段和来源报错 |
| 慢读取者导致调度空转 | 输出队列积压时，0.4 秒暂停的单进程 CPU 时间约 405 ms | 无可运行任务时等待事件，由读队列、提交、取消、释放批次和关闭唤醒。相同探针约 0.035 ms，两次都生成 8 个 token |
| 批耗时标为请求耗时 | 旧的 request p50/p95 实际取每次整批调用时间 | benchmark v3 改为 batch p50/p95，连续流的单请求指标仍独立计算 |
| CUDA BPE 词表默认和导入校验不一致 | 部分档位默认 32,768，未配置环境变量时导入路径未必检查词表大小 | 六个 CUDA BPE 启动档位统一 13,000，导入与验收共用目标值。CPU 冒烟和词分词实验仍是独立入口，旧 checkpoint 仍按自身词表和指纹认证 |
| 磁盘写满后无法重试相同步 | 注入 ENOSPC 使 optimizer 保存失败，旧代码遗留 model 文件，再次保存报 immutable selector exists | 处理异常时只清理本次发布且仍属于本次调用的未提交文件。已有元数据提交标记时保留资产。注入 optimizer 与 metadata 写失败均验证了保留前一有效 checkpoint、原选择器可重试和重试后可加载 |

## 十项审计范围

| 项目 | 本轮证据 | 覆盖边界 |
| --- | --- | --- |
| Transformer 数学 | 独立参考覆盖 causal/GQA/RoPE/滑窗，真实 13,000 词 CLM 的 BF16 同权重同输入，PyTorch math SDPA 对 Flash SDPA 的 logits 最大差 0.0087890625，梯度最大差 0.0010070801 | 外置 FA2/FA3 未实测。PyTorch Flash SDPA 结果不代表这些库 |
| 数据和 loss | BASE shift、SFT assistant 目标、EOS、padding、忽略位和非均匀权重参考回归；修复平铺别名 | BASE 为连续流 packing。`mask_document_boundary_targets` 控制 BOS 目标监督，不提供文档间注意力隔离。独立文档注意力不是当前 BASE 契约 |
| Optimizer | AdamW 大 batch 对不均匀、带 mask 和权重的 microbatch 累计，比较梯度及更新结果。既有 Muon、权重衰减与调度回归重跑 | 多卡梯度累计与所有 AMP overflow 场景未执行 |
| Checkpoint | 真实 BF16 BASE 连续 3 步对 1+2 步，未加权 Liger 和加权 native 路径分别逐位一致。LCCC-base artifact 流程、写失败重试、模型与 tokenizer 指纹覆盖 | 跨多卡中断点矩阵及真实全阶段 BASE→SFT→DPO→RL 继承未覆盖 |
| Tokenizer | RustBPE 实际训练产出 13,000 词，重新加载验证字节表，混合中文、英文、数字、Emoji 往返，跨引擎边界测试重跑 | 13,000 诊断训练使用 train 切片与显式 unaudited-data 模式，不是正式 tokenizer 质量验收 |
| KV Cache | dense/paged、prefill/decode、GQA、ragged、页耗尽和引用回归，复现最后外部持有者淘汰 | 单卡，未证明真实 OOM 后或并发压力下长期运行可靠 |
| 生成和 API | greedy、批量、流式、短上下文、API token stop 回归。新增背压唤醒、尾页保留、batch 延迟监控 | API 对多 token stop 明确报错，未新增多 token stop 支持 |
| 评测可靠性 | LCCC-base 分开使用 train、valid 和 test 文件，真实 BASE 验证及独立评测。覆盖已有数据准入 | 完整近重复、生产分布式样本去重、跨 checkpoint/seed 组合未验收 |
| 训练质量 | 4 条固定 LCCC-base 训练片段，120 步 CUDA BF16，train CE 9.5293→0.000911，未见验证片段 CE 9.4936→12.8414 | 可以稳定拟合小样本，同时观察到泛化退化。结果不能推广到正式数据或生产能力 |
| 系统恢复 | 磁盘写满故障注入、已有游标恢复、缓存分配失败、流式背压与取消 | 未进行真实断电、SIGKILL 残留自动恢复、Rank 崩溃、长时间显存碎片压力测试 |

## 可复核证据

日志位于云端 `/hy-tmp/nanochat-branch-review`。`followup-liger-ab.log` 和 `followup-backpressure.log` 保存同输入 A/B。`followup-storage.log` 保存写失败和 SFT/optimizer 定向测试。`followup-tokenizer.log`、`followup-overfit-verified.log` 保存实际 13,000 分词器和独立验证集结果。`followup-real.log` 保存两种 loss 路径真实 CLI 与恢复评测，最终回归见 `followup-all.log`。

## 真实 BASE CLI

同一份去重后的 LCCC-base 切片包含 128 条 train、64 条 valid、24 条 test 参考。三组都通过实际 BASE CLI、best/latest 评测、生成及恢复。连续 3 步与 1+2 步的模型状态和优化器状态均逐位相同。

| 配置 | 训练循环最终验证 BPB |
| --- | ---: |
| BF16，未加权 Liger 标量 CE | 8.080352 |
| BF16，配置 Liger 后按权重转入 native chunked CE | 8.080389 |
| BF16，真实训练的 13,000 词 RustBPE + BASE 默认 CE | 3.681926 |

前两组使用相同的小诊断词表，后一组使用 13,000 词训练产物。三步的小模型结果没有足够证据比较 tokenizer 或训练策略的质量。同形状显式改用滑窗及窗口 8 的 resume 请求被拒绝，日志为 `followup-semantic-resume.log`。生产分布式、外置 FlashAttention 和正式模型泛化仍需独立验收。

最终全量回归 **567 通过、5 跳过、102 子测试通过**。运行命令为 `NANOCHAT_DTYPE=float32 python -m pytest -q tests --junitxml=../followup-all.xml`，真实 CUDA BF16 另按上表运行。云端与本地的 378 个已跟踪源码文件按统一换行后的路径和内容合成 SHA-256 一致，为 `ce5614e3c906b3dc40bcb872ede04234c5b8d95c3a236fadeced380cda5d9699`。
