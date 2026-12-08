# 配置一致性

检查 GPTConfig、GPT、训练 CLI、checkpoint metadata、KV 几何和导出 manifest。模型已复制调用方配置，selective 层列表已归一化为 tuple。现有 n_embd 与头数、GQA 可整除、RoPE 偶数 head_dim 校验属于构建门禁。

修复前，以 sequence_len=2、3 个 token、position_ids=[0,1,1] 调用，得到形状 [1,3,16]。位置编号合法也不能扩展注意力长度。修复放在 validate_forward_inputs，共用 forward 与 hidden_states，并保留独立的缓存偏移检查。CPU/CUDA 用例同时检查超限拒绝和精确边界通过。已部署的显式 CUDA 位置接口仍要求预先准备 RoPE 缓存。

真实 Base GQA 用 2 个 query head、1 个 KV head。SFT 从对应 Base step 3 继承 tokenizer、模型架构和 GQA，将运行上下文从 32 扩至 64 并写出新检查点。
