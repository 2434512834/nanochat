# BPB 与分布式汇总

BPB 按各 Rank 有效目标的 NLL 总和除以全局 UTF-8 字节数和 ln(2)。结构 token 与 mask 位置不计字节。归约完成后才判断 NaN/Inf，以便所有 Rank 同步失败。报告记录实际 input token slots、监督 token/行、计分 token/行和有效字节。

连续、transpose、permute、stride slice 均与独立 Python 参考一致。Gloo 双 Rank 夹具覆盖不均匀行数、空监督 Rank、不同字节数、零字节结构 token，全局计分结果和计数与参考一致。

真实 CUDA BF16 CPU FP32 均执行 `tasks.base.base_eval` 的 BPB。训练循环最终验证与独立评测的采样步数和数据顺序配置不同，各自应在同配置下比较。真实双 GPU NCCL 未执行。训练用 Parquet 调度会按 Rank 数补齐行批次，预算式 BPB 仍可能循环采样或重复尾部数据。真实数据的逐条样本 ID 去重和无遗漏验收未完成，此报告的实际 slot 表示实际处理位置，不能用于推断唯一源文档数。
