# 并发

检查连续批处理的请求生命周期、KV 页引用、短队列反压与取消路径。全量测试含 SSE 断连触发分页请求取消并保持服务可用、UTF-8 多 token SSE、取消项不占生成预算和异步 checkpoint/loader 事务覆盖。两段真实 GQA Base 用异步预取，恢复结果逐位相等。单模型运行时 RoPE 扩容应通过调度准备路径完成，生产并发及压力指标需要在目标服务拓扑下复验。

进程级 attention backend override 和 dispatch trace 为隔离诊断接口，服务运行仍使用自动分派。长上下文测量串行运行每个模型以避免混入另一请求的 trace。
