# 历史回归矩阵

测试路径均相对仓库根目录。各行证据来自本次云端测试两套门禁、额外 CUDA 定向回归或实际 CLI 回放。

| ID | 检查行为 | 证据入口 |
| --- | --- | --- |
| REG-01 | 等待 H2D 后再重用 pinned buffer | tests/training/test_base_packing.py，CUDA |
| REG-02 | 消费流等待 Event 并记录 Tensor 使用 | tests/training/test_base_packing.py，CUDA |
| REG-03 | 预裁剪范数溢出阻断更新 | tests/training/test_gradient_clipping.py |
| REG-04 | 零监督权重阻断更新 | tests/integration/test_authenticated_base_resume.py |
| REG-05 | 有限 microbatch 累加溢出、跨 Rank 通知 | tests/training/test_accumulated_loss_guard.py |
| REG-06 | 计分位置 NaN 被拒绝 | tests/evaluation/test_loss_eval.py |
| REG-07 | 有限大值 BPB 累加 | tests/evaluation/test_loss_eval.py，CPU 和 CUDA |
| REG-08 | z-loss 加权中间值安全 | tests/model/test_gpt_loss.py |
| REG-09 | 拒绝溢出的 SFT 权重总和 | tests/training/test_sft_mixture_weights.py |
| REG-10 | 拒绝无法表示的采样区间 | tests/training/test_sft_mixture_weights.py |
| REG-11 | 亚正常数采样边界下标合法 | tests/training/test_sft_mixture_weights.py |
| REG-12 | 第一次验证前保存及恢复 SFT | tests/integration/test_authenticated_base_resume.py |
| REG-13 | 255 上限只训练 192 个槽位 | tests/training/test_training_schedules.py，round13-real 日志 |
| REG-14 | Top-K 并列边界 | tests/training/test_rl_sampling_logprob_consistency.py |
| REG-15 | Top-P 阈值边界 | tests/training/test_rl_sampling_logprob_consistency.py |
| REG-16 | 极低温度采样 | tests/training/test_rl_sampling_logprob_consistency.py |
| REG-17 | 诊断采样受实际短上下文限制 | tests/inference/test_base_sampling_context.py |
| REG-18 | 末个上下文位置的评测计分 | tests/evaluation/test_dialogue_eval_contract.py |
| REG-19 | 禁止评测输出进入递归语料目录 | tests/evaluation/test_dialogue_eval_contract.py |
| REG-20 | BPB 绑定实际数据内容 | tests/evaluation/test_base_bpb_identity.py |
| REG-21 | LCCC 采样失败目录可重试 | tests/data/test_sample_lccc.py |
| REG-22 | 合法 ../ 路径可用 | tests/data/test_pretrain_source_hash.py |
| REG-23 | 跨集合泄漏优先触发门禁 | tests/data/test_audit_dialogue_corpus.py，round13-corpus.log |
| REG-24 | Scaling CLI 缩写参数无法绕过绑定 | tests/training/test_scaling_plan_evidence.py |
| REG-25 | 未完成的训练预算不算规模实验完成 | tests/training/test_scaling_plan_evidence.py |
| REG-26 | 单 GPU scaling_laws 启动命令 | round13-scaling-launcher.log，dry-run 直接运行 Python |
| REG-27 | 重复键、NaN、Infinity 和非法 UTF-8 返回 HTTP 400 | round13-http.log，云端回环 HTTP 实测 |
| REG-28 | 非法结构化响应不回显原文 | tests/system/test_http_streaming.py |
| REG-29 | 副本梯度槽位错配 | tests/training/test_distributed_gradient_sync.py，双进程 CPU Gloo |
| REG-30 | 低精度梯度归约防溢出 | tests/training/test_distributed_gradient_sync.py，双进程 CPU Gloo |

REG-29、REG-30 的生产 NCCL 运行不属于本轮验收。REG-26 的实际训练由独立的真实 Base 回放覆盖，规模实验启动器只用了 dry-run。
