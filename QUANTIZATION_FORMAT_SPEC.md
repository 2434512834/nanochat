# 原生量化格式 v1

|量化格式|权重精度|激活精度|实际计算内核|实测设备|
|---|---|---|---|---|
|W8A16 / W4A16|有符号 8/4|BF16|REFERENCE_DEQUANT，F.linear|4060 Ti|
|整数参考|8/4|FP32|解包 + F.linear|CPU、4060 Ti|
|int8_native|8|动态 INT8|NATIVE_LOW_PRECISION，_int_mm，INT32 累加|4060 Ti|
|int4_fused|4|FP32|FUSED_DEQUANT_GEMM，Triton tl.dot，FP32 累加|4060 Ti|
|FP8 存储|E4M3FN / E5M2|浮点|字节重解释再浮点计算，E5M2 仅编解码与缓存测试|CPU，E4M3 另测 CUDA|
|FP8 训练|E4M3 操作数|E4M3|_scaled_mm，梯度 E5M2|4060 Ti|
|MX|E2M1|模拟 E4M3|参考或按输出行分块解包|CPU、4060 Ti|
|NF4|固定 16 级表|FP32|查表与 F.linear|CPU、4060 Ti|

配置 method 为算法，weight_dtype 为表示，backend 为执行路径。auto 保守采用 reference。显式 fused/native 默认严格，allow_fallback 仅对可识别的不支持情形回退并记录原因。整型原生填充 M/N/K 至 32，K≤131071。融合 W4 使用按 K 分组的对称码，索引须能装入 int32。设备探针 32×32 实测 INT8、E4M3 成功，双 E5M2 乘法 UNSUPPORTED。E5M2 与 E4M3 混合反向由训练实测。Triton 3.5.1，未安装 torchao、safetensors。

## 轴、缩放和序列化

每行末轴为 K，分组 32/64/128/256 或块宽 32，尾部补零后按实际宽度截断。张量单比例、每输出通道单比例或每行每组独立。整数对称 qmax=127/7，s=max(abs(x))/qmax，q=round_even(clamp(x/s))。非对称区间先包含零，s=(hi−lo)/(255 或 15)，z=clip(round_even(−lo/s))，存无符号码，恢复 (q−z)s。全零 s=1，普通 s 最小取 FP32 正规数下限。A8 逐 token 对称；KV 每 token 每头 K/V 独立，可分块。写入不重新缩放历史。读取时重建当前层历史，无常驻浮点副本。

INT4 行内低半字节在前，有符号码为补码，奇数宽末尾高半字节补零。NF4 使用 codec.NF4 非均匀码本，邻值中点分界。浮点编码限制到格式上限。MX 复用 mx_quant，32 元素共享偏置 127 的二次幂指数，255 非法。普通缩放 FP32，MX 实际存 E8M0，原生 INT8 使用 INT32，覆盖通用浮点策略。

packed_weights.bin 按 index.json 顺序存本机小端连续原始张量，含 codes、scales、可选 zeros、divisor 和未量化参数。model_config.json、quantization_config.json、tokenizer.json、report.json 与前两文件均绑定 manifest.json。来源模型文件 SHA256、checkpoint ID、校准摘要和目标模块一并记录。清单自身摘要由转换报告带出，跨信任边界需另行固定可信摘要。拒绝额外文件、软链接、形状或偏移错误。加载使用 meta 构造和 assign，不读取训练权重。仅支持可信本地目录，摘要不提供发布方签名。
