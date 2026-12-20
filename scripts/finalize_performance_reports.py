"""Add reviewable summaries to measured precision and attention JSON files."""
import json
from pathlib import Path

ROOT = Path("outputs")
precision_path = ROOT / "precision_performance_report.json"
attention_path = ROOT / "attention_performance_report.json"
precision = json.loads(precision_path.read_text())
attention = json.loads(attention_path.read_text())
runtime_path = ROOT / "runtime_compile_report.json"
runtime = json.loads(runtime_path.read_text()) if runtime_path.exists() else {"rows": []}
versions = dict(git_head="2295781aafd58205433cea78794b5fea4c2e88e0",
                worktree="dirty; includes pre-existing user edits", driver="621.47",
                triton="3.5.1", flash_attn="2.8.3", fla_core="0.6.2")
precision["environment"] = versions
precision["command"] = "~/.venvs/nanochat-fa2-cu128/bin/python -m scripts.bench_precision_training"
precision["method"] = "20 matched pre-measurement updates (Graph: 10 eager warmup + capture rollback + 10 replay), then 30 measured full AdamW updates; CUDA Event stages; fixed synthetic GPU-resident tokens; no loader/compile/capture in steady-state timing"
precision["precision_roles"] = {
    "fp32_strict": dict(parameters="fp32", compute="fp32", activations="fp32", gradients="fp32", optimizer="fp32 AdamW", reduction="none (single GPU)"),
    "fp32_tf32": dict(parameters="fp32", compute="fp32 with TF32 matmul allowed", activations="fp32", gradients="fp32", optimizer="fp32 AdamW", reduction="none (single GPU)"),
    "bf16": dict(parameters="fp32 master", compute="bf16 linear/attention", activations="bf16", gradients="fp32 master parameters", optimizer="fp32 AdamW", reduction="none (single GPU)"),
    "fp16": dict(parameters="fp32 master", compute="fp16 linear/attention", activations="fp16", gradients="fp32 master parameters, GradScaler", optimizer="fp32 AdamW", reduction="none (single GPU)"),
    "fp8_tensorwise": dict(parameters="fp32 master", compute="eligible linear FP8; other ops BF16", activations="BF16 with FP8 GEMM inputs", gradients="fp32 master parameters", optimizer="fp32 AdamW", reduction="none (single GPU)")}
precision["blocked"] = ["FP16 CUDA Graph: isolated benchmark does not capture dynamic GradScaler step/update",
                         "GPU utilization and Tensor Core occupancy: no synchronized NVML/Nsight measurement",
                         "distributed gradient reduction: single-GPU test",
                         "continuation equivalence and long-run training quality: not established for all precision paths"]
precision["numeric_scope"] = "Final loss, gradient finiteness, parameter finiteness and FP16 scaler scale checked; cross-precision quality and graph/eager state parity remain unverified"
precision["runtime_compile"] = runtime
precision["gains_pct"] = {}
for case in sorted({r["case"] for r in precision["rows"]}):
    rows = [r for r in precision["rows"] if r["case"] == case and "tokens_s" in r]
    if len(rows) == 2:
        eager_row = next(r for r in rows if r["mode"] == "eager")
        graph_row = next(r for r in rows if r["mode"] == "graph")
        precision["gains_pct"][case] = 100 * (graph_row["tokens_s"] / eager_row["tokens_s"] - 1)
precision_path.write_text(json.dumps(precision, indent=2, ensure_ascii=False, allow_nan=False))

attention["environment"] = versions
attention["command"] = "PYTHONPATH=$HOME/.venvs/nanochat-fla-0.6.2:$PYTHONPATH ~/.venvs/nanochat-fa2-cu128/bin/python -m scripts.bench_attention_training_audit"
attention["method"] = "Per-architecture default and optimized full AdamW updates; 10 warmup, 30 measured; CUDA Event stages; synthetic continuous sequences; fixed seed and tokens within each architecture"
attention["paired_gains_pct"] = {}
for name in sorted({row["name"] for row in attention["rows"]}):
    rows = [r for r in attention["rows"] if r["name"] == name and "tokens_s" in r]
    if len(rows) == 2:
        default = next(r for r in rows if not r["optimized"])
        optimized = next(r for r in rows if r["optimized"])
        attention["paired_gains_pct"][name] = (optimized["tokens_s"] / default["tokens_s"] - 1) * 100
attention["numeric_scope"] = {
    "qsa_local_ab": "outputs/qsa_local_ab.json: first loss equal, gradient max abs 2.86e-5, parameter max abs 5.99e-4; not accepted as optimizer-state equivalence",
    "tests": "146 passed, 2 skipped across precision, FP8, attention kernels, document boundaries, DSA, GDN/QSA, attention upgrades, checkpoint and resume tests",
    "limitations": "Per-architecture 30-step timings check finite loss/gradients/parameters, not full logits, optimizer-state, resume, document isolation, or long-run quality parity"
}
attention["blocked"] = ["Optimizer-state and resume parity for every optimized attention path not completed",
                        "Document-isolated 2048-token matched A/B not completed",
                        "Attention torch.compile and CUDA Graph+compile steady-state runs not completed",
                        "GPU utilization and Tensor Core occupancy not measured"]
attention_path.write_text(json.dumps(attention, indent=2, ensure_ascii=False, allow_nan=False))

def number(value, digits=1):
    return "—" if value is None else f"{value:,.{digits}f}"

plines = ["# 全精度训练性能审计", "", "## 环境与方法", "",
          "RTX 4060 Ti 16GB，WSL2，PyTorch 2.9.1+cu128，CUDA 12.8，驱动 621.47，Triton 3.5.1，FA2 2.8.3。Git HEAD `2295781`；工作树含先前未提交改动。",
          "", "统一 GQA-2，4 层、宽 512、词表 8192、batch 2、序列 2048、固定种子和 GPU 常驻随机 token；FP32 主权重，fused AdamW，学习率 3e-4。Eager 与 Graph 均在 20 次完整更新后测 30 次；Graph 捕获的更新会回滚，不计入 20 次。CUDA Event 计阶段，墙钟计完整步。单 GPU 无梯度归约。", "",
          "| 精度 | 执行 | 前向 ms | 反向 ms | 归约 ms | AdamW ms | 完整步 ms | token/s | allocated MiB | reserved MiB | 同精度 Graph 收益 |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
for row in precision["rows"]:
    stage = row.get("stage", {})
    plines.append("| " + " | ".join([row["case"], row["mode"], number(stage.get("forward_ms")),
        number(stage.get("backward_ms")), number(stage.get("reduction_ms")),
        number(stage.get("optimizer_ms")), number(row.get("wall_step_ms")),
        number(row.get("tokens_s"),0), number(row.get("peak_allocated_mib"),0),
        number(row.get("peak_reserved_mib"),0),
        number(precision["gains_pct"].get(row["case"]))+"%" if row["mode"] == "graph" and row["case"] in precision["gains_pct"] else "—"]) + " |")
plines += ["", "Graph 行的 allocated 峰值在捕获后重置统计，只代表重放阶段；reserved 包含捕获池。两者不可直接与 Eager 峰值比较。", "",
           "## BF16 运行时组合", "", "独立代表配置按相同 20 次预热更新和 30 次正式更新测试；首次编译与捕获不在稳态计时内。", "",
           "| 模式 | 完整步 ms | token/s | 首次准备 s | 状态 |", "|---|---:|---:|---:|---|"]
for row in runtime["rows"]:
    plines.append("| " + " | ".join([row["mode"], number(row.get("wall_step_ms")),
                    number(row.get("tokens_s"),0), number(row.get("setup_s")),
                    row.get("status", "运行成功；状态对照待验收")]) + " |")
plines += ["", "首次准备时间受 Inductor 缓存影响；编译/Graph 组合没有完成独立的 optimizer-state 与续训对照，速度数字不构成生产启用建议。", "",
           "## 精度职责与发现", "", "FP32 严格模式关闭 TF32；FP32 TF32 模式允许 Tensor Core 近似矩阵乘。BF16/FP16 将 Linear 权重从 FP32 主参数转换为计算精度，梯度和 AdamW 状态仍随 FP32 参数存储。FP16 启用 GradScaler。FP8 Tensorwise 仅转换符合形状条件的 Linear，其余计算仍为 BF16；`_to_fp8` 每次执行 amax、FP64 标度计算、夹紧和布局转换，反向还要量化梯度，因此本形状下慢于 BF16。Softmax/交叉熵没有在本轮改为低精度。", "",
           "同精度 Graph 相对 Eager 的收益和精度间差距见上表；跨精度的 loss 轨迹不能直接当作训练质量结论。所有已完成行的末步 loss、末步梯度和参数均有限；FP16 scaler 末值记录在 JSON。", "",
           "## 审计发现与数值边界", "", "`attention_common.Linear` 每次前向按激活 dtype 转换 FP32 权重；同 dtype 的 `.to` 是无复制路径。`fp8.py` 的转置 contiguous 和反向重新量化是额外带宽与 kernel 来源，删除前需保留量化语义验证。`fa2_train.py` 的分段路径会拼接输出，并在反向保证 contiguous；本轮用完整 FA2，未将分段路径冒充该结果。GDN/QSA 的主要瓶颈在注意力报告中。", "",
           "现有精度、FP8、注意力内核、文档边界、DSA、GDN/QSA、注意力升级及 checkpoint/恢复测试：146 passed，2 skipped。未完成逐精度 logits、优化器状态及续训对照，因此这些有限性检查不能代替完整数值验收。", "",
           "## BLOCKED / 未完成", ""]
plines += [f"- {item}" for item in precision["blocked"]]
plines += ["", "## 复现", "", "```bash", "cd /mnt/d/Python/nanochat",
           precision["command"], "```", "", "原始逐步 CUDA Event 样本和损失在 [JSON](precision_performance_report.json)。"]
(ROOT / "precision_performance_report.md").write_text("\n".join(plines)+"\n")

alines = ["# 注意力完整训练步性能审计", "", "## 环境与方法", "",
          "RTX 4060 Ti 16GB，WSL2，PyTorch 2.9.1+cu128，CUDA 12.8，驱动 621.47，Triton 3.5.1，FA2 2.8.3，fla-core 0.6.2。Git HEAD `2295781`；工作树含先前未提交改动。",
          "", "4 层、宽 512、8 查询头、batch 2、序列 2048、BF16、相同词表和随机 token。各架构从固定种子初始化；不同架构的参数量和工作量不同，只在同一架构内计算优化收益。fused AdamW，学习率 3e-4。每行预热 10 个完整更新、测 30 个完整更新；CUDA Event 计阶段，墙钟计吞吐。连续序列，无文档隔离掩码。", "",
          "| 架构 | 路径 | 参数 M | 前向 ms | 反向 ms | AdamW ms | 完整步 ms | token/s | allocated MiB | 提升 |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
for row in attention["rows"]:
    if "tokens_s" not in row:
        alines.append(f"| {row['name']} | BLOCKED | — | — | — | — | — | — | — | — |")
        continue
    gain = attention["paired_gains_pct"].get(row["name"]) if row["optimized"] else None
    stage=row["stage"]
    alines.append("| " + " | ".join([row["name"], row["backend"], number(row["params"]/1e6,2),
        number(stage["forward_ms"]), number(stage["backward_ms"]), number(stage["optimizer_ms"]),
        number(row["wall_step_ms"]), number(row["tokens_s"],0),
        number(row["peak_allocated_mib"],0), "—" if gain is None else number(gain,1)+"%"])+" |")
alines += ["", "Dense GQA/MHA/MLA 使用 FA2。递归路径使用 FLA，DSA、Gated DSA 和 CSA2 使用整段 Torch；4060 本地内核按正式连续 BF16 条件启用。表中归约阶段为 0 ms，因为单 GPU 没有分布式 all-reduce。完整步包含梯度清空、前向 loss、反向及 AdamW 更新，不含数据加载和首次初始化。", "",
           "## 正确性与优化结论", "", "本轮接受的是现有整段/FLA 执行路径的配置收益；没有合并新的注意力数学实现。所有 30 步行的 loss、末步梯度和参数有限。QSA 本地内核 A/B 首步 loss 相同，梯度最大绝对差 2.86e-5，首步参数差 5.99e-4；尚不能据此通过优化器状态、续训及长期质量验收。一次尝试简化 QSA 对齐组号的改动慢约 1%，已撤销。", "",
           "现有精度、FP8、注意力内核、文档边界、DSA、GDN/QSA、注意力升级及 checkpoint/恢复测试：146 passed，2 skipped。现有历史性能审计另有 Graph 与单层 profiler 数据，但它来自不同工作树，不合并为本轮同条件实测。", "",
           "## 瓶颈与下一步", "", "QSA 未启用本地内核时按块稳定排序、gather、SDPA 并在反向重算，CPU 提交与大量小 kernel 占主导。DSA 仍需整段评分和选择，多 KV 头还有稠密 mask 开销。FP8 的逐层动态量化也增加完整步耗时。下一步应先做同精度 logits、梯度、AdamW 状态与续训配对门禁，再尝试 QSA gather/选择融合和 FP8 量化缓存或融合；每项仍以完整训练步 A/B 决定是否保留。", "",
           "## BLOCKED / 未完成", ""]
alines += [f"- {item}" for item in attention["blocked"]]
alines += ["", "## 复现", "", "```bash", "cd /mnt/d/Python/nanochat", attention["command"], "```", "", "[原始逐步数据](attention_performance_report.json) · [QSA 配对数据](qsa_local_ab.json)"]
(ROOT / "attention_performance_report.md").write_text("\n".join(alines)+"\n")
