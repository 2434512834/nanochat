# 初始化和权重共享

PASS。三层融合 QKV GQA、四个 query head、两个 KV head、宽度 64、种子 761，压测 tie_embedding 两个取值。期望方差参考为默认 std=0.02，残差输出投影按 0.02/√(2×3)=0.008165，RMSNorm 权重为 1，LM Head bias 为 0。逐张量计算 weight/bias mean、std、L2 norm，在 GPU 上检查经验 std 对解析参考的相对误差不超过 12%。完整参数统计见 round5-train-probe.log 的 init_param 记录。

| 配置 | 唯一参数量 | 可训练参数量 | embedding/head 共享元素 |
| --- | ---: | ---: | ---: |
| tied | 996640 | 996640 | 835584 |
| untied | 1832224 | 1832224 | 0 |

共享模式检查同一 Parameter 的对象身份和集合唯一性。参数覆盖检查及冻结参数排除见优化器现有测试。本轮三层统计不外推到生产深度。
