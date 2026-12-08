# 数据血缘

LCCC-base 压缩原始文件 SHA256 在服务器重算。

| Split | SHA256 | 用途 |
| --- | --- | --- |
| train | 2162e0ed923fba62329cabf7e1493fbe59248afc94a62508e4abdea61e624627 | 128 条 Base、32 条 SFT |
| valid | 5cc27e7ac3447c5a31386178f82ff01cab56e27827445ef8d429809301491759 | 64 条 Base、16 条 SFT |
| test | cf8757587bdb8f360cc94fc38baadf9e185bad65a26155527a8430c048676016 | 24 条独立参考，供长上下文和量化探针取样 |

Base 切片按分区保留并跨分区精确去重。Parquet 数据指纹为 sha256:33aa57992fb8b8c35a405b6f39767d8920a4917152541f9bf76584b50b8d8b72，128/64 行和 10,910/5,532 个规范化字符。SFT 首两轮消息转为 prompt/completion，经真实 SFT audit 审核成功，训练入口重新核对审计指纹。13,000 词表 BPE 从训练语料产物复用。原始测试数据未参与本轮训练、选 best 或 tokenizer 重训。全量语料近重复未经本轮验收。
