# 推理与评测审计

- 对话评价现在使用 Engine 的上下文公式。最后一个 token 从现有 logits 采样，不需要额外 KV slot。
- 对话评价产物可由现有 attestation 工具读取，报告按实际 checkpoint 身份和选中数据绑定，并避免生成的 JSON 再混入下一轮语料。
- 定向和全量测试覆盖短 context、EOS、已支持的 token stop、CLI/HTTP 流式生成、UTF-8、paged KV 回滚和慢消费者背压。
- API 多 token stop 仍是显式不支持的功能。没有新增对任意字符串 stop 的准确匹配，也没有改变聊天协议。

实际 CUDA 对话评测使用独立 LCCC-base test 切片及已保存的 BASE step 3，8 条中 1 条生成、7 条因 32 token 上下文跳过。输出通过 attestation 读取，保留已解析的 checkpoint SHA-256。日志 `round3-dialogue.log`。
