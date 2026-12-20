# 训练数据公平性实验

原有策略保持默认。开始新实验时，在原训练命令末尾添加下表参数。保持数据、随机种子、上下文长度和预算一致。续训时沿用原策略。

| 入口 | 参数 | 生效范围 |
| --- | --- | --- |
| scripts.base_train | `--fair-packing` | 队首优先，长文每次占一行后将剩余部分移到队尾，行内选择最早能放下的文档。自动启用来源追踪。 |
| scripts.chat_sft | `--sft-packing-policy fair` | 在当前缓冲区选择最早能放下的完整样本，保留完整回复、监督掩码和拒收规则。 |
| scripts.train_lccc_width24 | `--fair-packing` | 同时传给 Base 和 SFT。 |
| scripts.stage_train 及其 CPT、蒸馏、DPO、RLVR、Agent 入口 | `--sampler fair` | 按任务计划或回放比例累积来源权重，每次选择累计欠额最大的来源，再按跨卡全局序号遍历来源内样本。 |
| scripts.post_train | `--fair-packing` | 对训练和回放池应用加权轮转及池内无放回抽样。 |
| scripts.chat_rl | `--fair-packing` | 按全局游标遍历训练集，整个运行的最后一批循环补齐，可能增加更新数。 |
| scripts.indexer_train | `--fair-packing` | 每个窗口更新一次，前后重叠一个上下文 Token。会额外分词一次来计算总步数，设置 expected-steps 时应按窗口计数。 |
| scripts.reward_train | 无需参数 | 全批次拟合每轮覆盖全部特征，记录样本数、总访问量和拟合吞吐。 |

Base 和 SFT 的公平性限于已经进入缓冲区的样本。上游混合比例仍由数据集和打乱策略决定。按来源权重抽样的阶段以样本数为单位，长样本可能占用更多 Token。已有联合策略和难度课程要求 uniform，不能与 fair 叠加。

## 统计口径

- Base 的 `data/mean_wait_turns` 和 SFT 检查点的 `mean_wait_turns` 统计一次入队至取出之间其他样本或续段被取出的次数。阶段采样器的 `max_source_wait_draws` 是各来源已结束的最长等待间隔。两者都不计墙钟时间。
- Base 的 `data/pending_tail_tokens` 是已开始但仍待处理的正文 Token 数。停止训练时要连同 `data/cropped_tokens` 和拒收数一起看。SFT 的 `cropped_tokens_seen` 按读取时计数。
- Base 的 `data/source_token_share` 和 SFT 的 `sft_source_target_share` 按已提交监督目标计数。阶段采样器的 `source_share` 按抽样次数计数。
- 比较相同预算下的有效吞吐。Base 看 `train/valid_tok_per_sec`，SFT 看 `valid_targets_per_second`，独立 RL 看混合奖励组的采样目标吞吐。阶段训练记录每卡样本吞吐，奖励头的拟合吞吐不含特征提取。

## WSL 合成数据对照

CPU 独立文档模式，批量 4、上下文 256、缓冲区 32、分词批量 16，按顺序重复 128 组长度为 4096、11、19、53、101、37、8、254 的文档。两组均开启来源追踪，完整消费有限数据集。首轮预热，后续三轮取中位耗时。

| 指标 | 原策略 | fair |
| --- | ---: | ---: |
| 前四批开始处理的文档 | 1 | 44 |
| 正文监督目标数 | 586112 | 586112 |
| 裁剪 Token | 0 | 0 |
| 有效填充率 | 99.72% | 99.54% |
| 加载器有效 Token/s | 1654630 | 1783134 |

该实验使用合成分词器，首篇文档恰好可占满前四批。结果仅反映这个输入顺序下的装箱行为。真实训练还需比较相同训练预算下的分来源验证损失、尾段积压、有效吞吐和最终任务指标。

## Base 长短文档监控

默认策略和 fair 都按正文长度是否超过上下文长度区分长短文档。短文放不下时留到下一行。长文续段重新插入 BOS，保留正文，但跨段上下文会重置。

- `data/long_cropped_tokens` 统计装箱时实际丢弃的长文正文。整篇拒收另看 `data/rejected_rows`。
- `data/pending_tail_tokens` 取每卡最后一个已提交微批结束时的积压量再求和。中途停止时，这部分正文尚未训练。
- `data/short_fragments` 统计未完整放入的短文片段数，与 `data/short_chunks` 对照。新训练两种策略下前者都应为零。
- `data/mean_fetch_ms` 是当前更新中各卡每次取下一批的平均墙钟毫秒数，可能与 GPU 计算重叠。结合 `train/valid_tok_per_sec` 判断实际收益。
- 默认策略加 `--track-packed-refs` 即可记录 `data/source_token_share`。fair 自动开启。连续模式下跨文档 BOS 目标计入预测它的前一篇文档。

本次在上述 WSL 合成样本上交替运行修改前后版本，预热后取五轮中位数。按片段长度直接计数后，默认策略从 1,841,585 提升至 1,932,963 有效 Token/s，fair 从 1,596,933 提升至 1,760,937。连续和独立模式下逐批核对目标张量及来源记录，均与修改前一致。此结果仅衡量开启来源追踪的 CPU 加载器。
