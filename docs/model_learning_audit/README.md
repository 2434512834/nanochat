# nanochat 学习能力审计

**有限通过。** 解决了可复现的短序列梯度干扰，复制记忆和受控内容泛化通过。通用中文精确生成及跨长度泛化未通过。按用户要求停止，保留已完成的 52/60 个阶梯格点。

|实验|原路径|修正或扩充后|
|---|---|---|
|D4 同批次 320 步复制|0/128|128/128，空答 0|
|原生 16 次累积 640 步|未做同预算旧对照|128/128，旧验证 0/12|
|800 步验证 CE|6.667014|5.321943|
|800 步 276 题空答|268/276|0/276，18 条未正常结束|
|800 步 276 题精确命中|0/276|0/276|
|最终专项模型 FP32 与 BF16|独立新组合|复制、数字、大写、倒序各 256/256，8 字符复制 0/256|

[训练链路](training_pipeline.md) · [首词诊断](eos_diagnosis.md) · [隐藏状态](hidden_state_analysis.md) · [注意力](attention_analysis.md) · [梯度](gradient_analysis.md) · [记忆](../../实验报告/专项测试/memorization_results.md) · [泛化](../../实验报告/专项测试/generalization_results.md) · [学习率](learning_rate_ablation.md) · [容量](model_capacity_ablation.md) · [十四项结论](final_recommendations.md)

## 范围与复现

WSL Linux，RTX 4060 Ti 16GB，基线 2771ac156d5a7d8de09b9da28bcf20c1e6e1974d 含既有本地修改。在隔离副本先重跑旧诊断，再对 DSA 选择、CE、参数更新、保存恢复和 CLI 做对照。风险是误伤长序列、丢失梯度或旧断点不兼容。仅为 distill_train 增加可选 --dsa-exact-short-backward，生产修改前核对两个原文件。原始 800 和 3000 步重跑各 43/43 个张量与存档逐位一致，验证损失分别 6.667014 与 7.315593。

[原始实验目录](../../outputs/model_learning_audit/) 包含 [定向回归 282 项通过](../../outputs/model_learning_audit/final.xml)、[权重复核](../../outputs/model_learning_audit/reproduce.json)、[诊断权重](../../outputs/model_learning_audit/checkpoints/) 和 SHA-256。coverage 第 960 步是最终窄域模型，fair640 为原生复制，replay_exact 为修正后的通用中文失败样本。均不作正式发布。未做全仓回归和长期验收。

在仓库根目录用已配置的 WSL 环境复现原生复制。输出目录须为空。

```bash
export B="$PWD/outputs/lccc_dsa_base_ab/base_checkpoints/dsa_4096_new"
export O="$PWD/outputs/model_learning_audit"
export PYTHONPATH="$PWD:$PWD/docs/final_cleanup:$PWD/docs/model_learning_audit"
bash docs/model_learning_audit/native.sh /tmp/nanochat-copy-new --steps 640 --save-every 320 --dsa-exact-short-backward
python -m pytest -q tests/test_learning_audit.py tests/test_dsa.py
```

独立批训练使用全新 O 目录，Z 指向含 dataset、sft1、sft2 的归档，PUBLIC 指向含 router_prompts 的公开题目录。本次 WSL 归档为 /home/dev/zh23final.uNmZLB 与 /home/dev/final-cleanup.LglkX4um/curriculum。顺序为 runner.py、transfer.py、varied.py、coverage_train.py。原生中文重放用 replay.py original、exact 或 full。诊断探针使用 TORCH_COMPILE_DISABLE=1。所有生成均为纯模型，公开题在生成结束后独立打分。
