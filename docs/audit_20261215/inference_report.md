# 推理审计

checkpoint_manager.load_checkpoint_with_tokenizer 校验清单、权重和分词器绑定，build_model 重建配置。探针计时直接复用训练后的模型，单独测量 checkpoint 读取。未把读取计入首 token 延迟。

engine.Engine.generate_steps 在推理模式按提示长度和生成预算分配缓存，单样本复用，多候选继续时复制前缀。只对末位投影，逐步传入新 ID。GPT 校验层数、KV 头、容量、dtype 和位置，最后一层推进，保留 smear 所需前一嵌入。temperature=0 验证后走贪心，同分优先低 ID。随机路径做候选过滤和采样。assistant_end、BOS、预算均可结束。

|同模型同输入对照|中位数|吞吐|
|---|---:|---:|
|128 token prefill 含分配|1.63 ms|约 7.86 万 token/s|
|Engine 首 token，输入已编码|2.21 ms|单请求|
|缓存续算 16 步|23.06 ms|694 token/s|
|全前缀重算 16 步|20.50 ms|781 token/s|

固定后续输入，排除采样和初始 prefill。此小模型短上下文下缓存慢约 12.5%，首轮探针方向相反。微基准受并行负载与校验开销影响，不能推广到生产。前缀 1、128、511 后追加一个 token，末位 logits 与完整重算最大绝对差均为 0，贪心一致。推理阶段 allocated 峰值约 47.01 MiB，含未卸载的训练状态，较起始高约 5.12 MiB。单份满长 KV 约 0.5 MiB。未测长时间并发泄漏。
