# 生成模式坍塌

16 个主题和表达各异的短 prompt，每例最多 14 token，固定 per-prompt seed。随机组使用温度 0.8 / top_k 40 / top_p 0.9。字符 distinct 指标来自真实 GenerationMetrics，token entropy 是聚合的输出经验熵（nat）。

| 权重和解码 | 唯一回答 | token entropy | Distinct-1 | Distinct-2 | 字符二元重复 | 两两字符 Jaccard |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base 贪心 | 7/16 | 3.5512 | .1959 | .2285 | .0215 | .3951 |
| Base 随机 | 16/16 | 5.3412 | .7083 | .9694 | .0026 | .0523 |
| SFT 贪心 | 7/16 | 3.8893 | .2640 | .3176 | .0223 | .3065 |
| SFT 随机 | 16/16 | 5.3436 | .7158 | .9552 | .0028 | .0518 |

四组平均长度均 14，停止率均 0，完整命中均 0。相同种子用修复前后的 Engine 重跑，表内指标一致。贪心输出重复和没有 EOS 是模型行为风险，随机多样性并未带来正确回答。正式模型的生成退化、重复句子统计和多种子验证为 NOT TESTED。日志 round5-behavior-before.log 与 round5-behavior.log。
