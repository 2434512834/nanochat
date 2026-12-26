# A04–A05 训练生命周期凭证

## 修改前记录

WSL Linux，Python 3.12.3，Torch 2.9.1+cu128。已读 AGENTS.md、回归规范、现有审计索引及本地 A01–A30 清单。main 在 969605f505095606950f5ed4fa35be52d92606be 与 github/main 同步，scripts/lifecycle_smoke.py、scripts/validation/training_evidence.py、训练脚本及多处源码已有修改。保护原文件、历史训练产物。新增 scripts/lifecycle_receipt.py、tests/test_lifecycle_receipt.py 和本文。

- 确认现有生命周期 smoke 经过 tokenizer → BASE → indexer → 七个 MID/CPT → SFT → cold_start → distill → DPO，逐个提升后可读决策、父模型、权重差异和生成。现有 audit_cycle 会重算评测、校验输入及 checkpoint、验证参数和优化器有限性。此链的 BASE/SFT 分片当前身份、run_records 事件逐步账、MID 各源预算与全局配额仍需交叉验证。MID 的 planned_tokens 是监督下限，不能当作硬上限。
- 调用链为新 CLI → 只读 plan 和 decision、tokenizer 训练指纹、training_evidence.audit_cycle、training_result._completed_checkpoint、dataloader 分片校验、训练事件与阶段预算 → 目录外独占发布。使用 /tmp/nc_full_01a2afb7/cycle 的现有证据，严禁启动训练任务、分布式或改写证据。
- 风险为旧报告套用、缺失父节点、训练或验证数据变化、预估预算与实耗混淆、重复提交、优化器不匹配、生成能力与训练状态混淆。复用现有只读校验，补充缺失证据的失败路径。覆盖九类历史风险中的数据、检查点、训练及数值；不修改 CUDA 流、推理、KV、优化器、分布式和性能路径。
- 验收包括未完成的运行、决策/父链错误、非有限值、无监督、训练事件断序、预算与覆盖不符、分片篡改及真实单机生命周期回读。区分状态核对与真实恢复、梯度重放、模型质量。

## 入口和审计结果

先有完整的 scripts.lifecycle_smoke 输出目录，其中包含 spec.json、wiring.json 和 run/。在 WSL 仓库根使用当前环境。下面最后一个参数必须是输入目录之外的新文件。脚本只读取原始证据，在 CPU 上重算最终贪心推理，精确比较四个词元。不要将其用于任意生产训练计划或多进程记录。

```bash
source ~/.venvs/nanochat-fa2-cu128/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NANOCHAT_OFFLINE=1 WANDB_MODE=disabled HF_HUB_OFFLINE=1 TORCH_COMPILE_DISABLE=1 NANOCHAT_DTYPE=float32
python -m scripts.lifecycle_receipt /tmp/nc_full_01a2afb7/cycle --out outputs/zh_crossed_01a2afb7_complete/lifecycle_verified.json
python -m pytest -q \
  tests/test_lifecycle_receipt.py \
  tests/test_validation_training.py \
  tests/test_lifecycle_regressions.py::test_fixed_budget_cannot_buy_supervised_balance_by_repeating_one_row \
  tests/test_lifecycle_regressions.py::test_resumed_replay_cannot_fill_primary_document_or_token_budget \
  tests/test_lifecycle_regressions.py::test_sft_parent_must_be_reachable_not_merely_present
```

- A04 复用采样顺序、SHA256、流重放与 BASE 验证指纹，重新计算实际读取分片的身份。绑定 run_id、attempt_id、tokenizer 和训练配置到事件与最终 checkpoint。BASE 采样 300 字符，训练 1 步共 64 个输入槽，56 个监督目标，损失 5.633596692766462。此 smoke 显式关闭了 BASE 独立终评，final_evaluation_complete 为 false。
- A05 校验 13 个提升决策、父链、wiring 的权重变化计数及评测结果，重算固定题和门槛。12 个阶段通过原生可恢复状态、优化器分片结构、绑定与有限性检查。indexer 只保存模型，按其契约不要求优化器。MID 七个子阶段共 768 输入、48 掩码、720 监督，依序监督 128、78、74、78、78、142、142。每阶段 target=2 是监督下限，另核验 2 个全局窗口、主域目标和覆盖。SFT 128 个输入槽，其中 120 实际输入与 8 填充，提交 6 条、60 监督，训练损失 5.636466026306152。最终模型重放结果与 wiring 一致。
- 目录内 139 个 JSON、JSONL、PT、Parquet 和归档文件校验前后字节摘要一致。核验期间一条独立 WSL 读取命令超时，恢复后完成上述验证。测试 48 项通过、0 失败、0 跳过。新增 25 项覆盖事件顺序、状态、预算、篡改分片后恢复 mtime、监督、掩码、目录与禁止覆盖。沿用已有错误父链和固定评测重算测试。新增代码不修改训练时的预算、模型和优化器，未做训练性能对照。
- 本轮结果为 PASS WITH LIMITATIONS。底层 audit_cycle 的状态原样保留为 PARTIAL。此证据能核查已发布记录的一致性，不能证实所有瞬时梯度、真实中断后逐位等价或正式模型能力。未在此入口启动训练、多卡或外部评测。
