# 最终验收

旧 checkpoint 恢复按明确指示排除，不计入阻塞门禁。单卡短跑、单卡正式长训、多卡正式长训分别判定。

| 范围 | 判定 |
|---|---|
| 单卡限定配置短跑 | **PASS WITH LIMITATIONS**，涵盖所测 BASE/GQA/FA2、历史计量及中文语料 2K–12K 执行。新格式 BASE、SFT 的 FP32/BF16/FP16 2+2 与 5+5 实际轨迹逐位通过。 |
| 单卡正式长训 | **BLOCKED**。编译 12K AdamW 的既有 FP32 参考门禁仍失败；全仓测试补跑遇到并行源码变更和归档拒绝，未形成单一版本的完整回归；三步中文模型检索未达到质量验收。 |
| 多卡正式长训 | **NOT TESTED**，当前 WSL 仅有单 GPU。 |

未改动默认重叠长度、注意力及 RoPE 数学。并行代码将 BASE/SFT 默认调整为独立文档隔离，Native RoPE 在训练行内连续，程序保留独立文档的注意力、标签及评估边界。计量补丁记录正常切窗的历史损失，长程能力需要独立的训练证据。

仓库九类风险复核以专项报告为准。loader 对 CPU buffer 和 CUDA 传输的生命周期未增添同步；数值与精度跑单卡现有内核；数据边界和断点按受测矩阵；推理检查全序列、KV 和预填；checkpoint、数据、分布式与性能各只在记录的范围内通过。

- [变更及根因](BUG_FIX_REPORT.md)
- [新格式续训](CHECKPOINT_COMPATIBILITY_REPORT.md)
- [历史信息计量](HISTORY_INFORMATION_LOSS_REPORT.md)
- [三种子消融与中文短跑](CONTEXT_ABLATION_REPORT.md)
- [注意力和位置数值](ATTENTION_NUMERICAL_REPORT.md)
- [当前工作树回归](REGRESSION_REPORT.md)
