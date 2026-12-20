"""Build the isolated performance audit deliverables from measured JSON files."""
import json
import platform
import statistics
import subprocess
from pathlib import Path

import torch

ROOT=Path("outputs/performance_audit")
ROOT.mkdir(parents=True,exist_ok=True)
def load(path): return json.loads(Path(path).read_text())
abba=load(ROOT/"gdn_qsa_abba.json")
factorial=load(ROOT/"gdn_qsa_factorial.json")
profiles={name:load(ROOT/f"profile_{name}.json") for name in ("default","optimized")}
linear=load(ROOT/"linear_profile.json")
precision=load("outputs/precision_performance_report.json")
attention=load("outputs/attention_performance_report.json")
runtime=load("outputs/runtime_compile_report.json")
head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
status=subprocess.check_output(["git","status","--porcelain"],text=True).splitlines()
env=dict(git_head=head,branch=subprocess.check_output(["git","branch","--show-current"],text=True).strip(),
         remote_main="2295781aafd58205433cea78794b5fea4c2e88e0",
         dirty_entries=len(status),python=platform.python_version(),torch=torch.__version__,cuda=torch.version.cuda,
         gpu=torch.cuda.get_device_name(),compute_capability=torch.cuda.get_device_capability(),
         vram_gib=round(torch.cuda.get_device_properties(0).total_memory/2**30,2),
         driver="621.47",wsl=platform.platform())
stages={
 "0_environment":"PASS", "1_unified_benchmark":"CONDITIONAL",
 "2_profiler":"PASS", "3_gdn":"CONDITIONAL", "4_qsa":"CONDITIONAL",
 "5_linear":"CONDITIONAL", "6_compile_graph":"CONDITIONAL",
 "7_fusion":"NOT_RUN", "8_lm_head_ce":"NOT_RUN", "9_optimizer_precision":"NOT_RUN",
 "10_storage_precision":"NOT_RUN", "11_attention_lengths":"NOT_RUN", "12_data_pipeline":"NOT_RUN",
 "13_combination":"NOT_RUN", "14_full_parity_resume":"NOT_RUN", "15_report":"PASS"}
result=dict(environment=env,stages=stages,abba=abba,factorial=factorial,profiles=profiles,
            linear_profile=linear,precision_report="outputs/precision_performance_report.json",
            attention_report="outputs/attention_performance_report.json",runtime_compile=runtime,
            acceptance="CONDITIONAL: no formal configuration change approved")
(ROOT/"results.json").write_text(json.dumps(result,indent=2,ensure_ascii=False,default=str,allow_nan=False))

a,b=abba["summary"]["default"],abba["summary"]["optimized"]
rows=abba["rows"]
def med(label,key): return statistics.median(r[key] for r in rows if r["label"]==label)
num=[r["vs_default"] for r in rows if r["label"]=="optimized"]
grad_rel=max(r["gradient_rel_l2"] for r in num)
grad_abs=max(r["gradient_max_abs"] for r in num)
param_abs=max(r["parameter_after_first_max_abs"] for r in num)
prof_a,prof_b=profiles["default"],profiles["optimized"]
factor_table="\n".join(f"| {int(r['fla_gdn'])} | {int(r['local_qsa'])} | {r['median_ms']:.1f} | {r['tokens_s']:,.0f} |"
                       for r in factorial["rows"])

(ROOT/"repository_audit.md").write_text(f"""# 全仓库性能审计（当前工作树）

## 保护与环境

`{env['branch']}` / `{head}`；工作树有 {len(status)} 项改动或未跟踪文件。本轮只新增 `experiments/performance/` 与 `outputs/performance_audit/` 的隔离文件，未修改正式配置、模型权重、Tokenizer 或训练数据。WSL Python {env['python']}，PyTorch {env['torch']}，CUDA {env['cuda']}，RTX 4060 Ti 16GB，SM 8.9，驱动 621.47。`git ls-remote github refs/heads/main` 返回 `{env['remote_main']}`，与本地 HEAD 相同；工作树未提交内容另计。

## 模块与热点

| 模块 | 审计观察 | 风险 |
|---|---|---|
| `scripts/base_train.py` / `nanochat/gpu_profiles/` | 精度、FA2、FLA、Graph、Compile 和检查点策略在正式入口组装；实验脚本不等于正式数据链路 | 高 |
| `nanochat/attention/gdn.py`、`delta_chunk.py`、`fla_train.py` | 默认分块递归与重计算导致大量小 kernel；FLA 整段在连续 BF16 路径减少启动 | 中 |
| `nanochat/attention/qsa.py`、`selection.py` | Indexer、稳定 Top-K、compact gather、SDPA 和重计算叠加；不得删稳定平局或文档隔离 | 高 |
| `nanochat/attention_common.py` | FP32 主权重在 BF16 Linear 前向转换；需要严格管理任何步内缓存的梯度与失效 | 高 |
| `nanochat/gpt.py` / `chunked_loss.py` | LM Head 与 CE 的整段、分块、重算路径已有实现，本轮未重新对照 | 中 |
| `nanochat/optim.py` | 正式 Muon+AdamW 参数组与实验 fused AdamW 不同，正式准入需单独测 | 高 |
| `nanochat/dataloader.py` / `dataset.py` / `prefetch.py` | 合成 GPU 常驻 token 无法代表真实吞吐和有效监督 token/s | 高 |

## 当前证据

三轮 ABBA、每行 5 步预热和 20 步完整更新：GDN+QSA 默认 {a['tokens_s']:,.0f} token/s，FLA+本地路径 {b['tokens_s']:,.0f} token/s，提升 {abba['summary']['gain_pct']:.1f}%；默认轮间 CV {a['wall_ms_cv_pct']:.1f}%，优化轮间 CV {b['wall_ms_cv_pct']:.1f}%。所有 4096 个目标 token 都参与监督，故本组合成输入的 nominal 与 valid token/s 相同。Profiler 的单步 CUDA kernel 数由 {prof_a['kernel_launches']:,} 降到 {prof_b['kernel_launches']:,}；Profiler 会改变绝对耗时，不能拿其单步时间替代 ABBA。

| GDN FLA | QSA 本地 | 完整步 ms | token/s |
|---:|---:|---:|---:|
{factor_table}

这四行是单轮诊断，不满足 ABBA 作为准入依据。两处瓶颈同时消除时收益最大。GQA-2 BF16 完整步中的 `aten::to` {next((r['count'] for r in linear['rows'] if r['name']=='aten::to'),0)} 次、`aten::_to_copy` {next((r['count'] for r in linear['rows'] if r['name']=='aten::_to_copy'),0)} 次；这些是全步算子计数，不能全部归因于 Linear 权重。逐步权重缓存尚无数值安全实现。

## 最大五项瓶颈与来源

1. GDN 默认分块递归的 kernel 启动与重算：实现路径，FLA 可改善。
2. QSA 选择、compact gather 和反向重算：架构增加检索工作，实现方式又放大 CPU 提交成本。
3. FP8 Tensorwise 每层动态量化：精度实现开销；该形状下慢于 BF16。
4. FP32 严格矩阵乘：4060 Ti 硬件算力与精度选择共同造成差距；BF16 更快，但需质量验收。
5. FP32 主权重到 BF16 的反复转换及未编译 Python 调度：实现开销，尚未证明安全缓存方案。

历史 `docs/attention_performance_audit.md` 另有模块级 profiler 与架构对照，但来自不同工作树，不混入本轮 ABBA。`torch.compile` 代表配置显示速度收益；编译图断裂、重编译次数和正式入口捕获尚未完成系统性审计。
""",encoding="utf8")

summary_lines=["# 实验总表", "", "| 阶段 | 状态 | 实测/限制 |", "|---|---|---|"]
descriptions={"0_environment":"分支、HEAD、脏工作树、GPU 与依赖已记录",
"1_unified_benchmark":"GDN+QSA 三轮 ABBA；其余架构沿用上一轮单次基准",
"2_profiler":f"kernel {prof_a['kernel_launches']:,} → {prof_b['kernel_launches']:,}",
"3_gdn":"FLA 贡献已做单轮 2×2 因子实验；stride 64/128/256 未跑",
"4_qsa":"本地路径贡献已做单轮因子实验；Top-K 32/64/128 与召回未跑",
"5_linear":"全步转换算子已计数；安全权重缓存 A/B 未跑",
"6_compile_graph":"BF16 Eager、Graph、Compile、Graph+Compile 已测；状态/续训待验收",
"7_fusion":"SwiGLU、RMSNorm、RoPE 融合未跑",
"8_lm_head_ce":"CE/LM Head 分块矩阵未跑",
"9_optimizer_precision":"Muon/AdamW 低精度状态未跑",
"10_storage_precision":"参数、梯度、激活精度矩阵未跑",
"11_attention_lengths":"512/1024/4096 全架构矩阵未跑",
"12_data_pipeline":"正式数据链路与 checkpoint 墙钟未跑",
"13_combination":"多优化组合只做 GDN+QSA 单轮因子诊断",
"14_full_parity_resume":"四步与 2+2 恢复配对尚未覆盖本轮候选",
"15_report":"所要求的八份文件已生成，未填推测性能数字"}
for name,state in stages.items(): summary_lines.append(f"| {name} | {state} | {descriptions[name]} |")
summary_lines += ["", "正式配置准入：**CONDITIONAL**。仅隔离路径有性能证据；未改正式默认值。GPU 时间与完整训练验收不足的项保留 NOT_RUN，环境不支持的 FP16 动态 GradScaler Graph 仍为 BLOCKED。"]
(ROOT/"experiment_summary.md").write_text("\n".join(summary_lines)+"\n",encoding="utf8")

(ROOT/"numerical_parity.md").write_text(f"""# 数值一致性验收

三轮 ABBA 的首步比较使用相同种子、模型形状、token、AdamW 与学习率。优化路径相对默认路径：最大 loss 绝对差 {max(r['loss_abs'] for r in num):.6g}，梯度最大绝对差 {grad_abs:.6g}，梯度最大相对 L2 差 {grad_rel:.4%}，首步更新后参数最大绝对差 {param_abs:.6g}。所有测量行的末步 loss、梯度和参数均有限。原始 JSON 中 FP32 余弦略大于 1 属于累加舍入；后续脚本已改用 FP64 计算该诊断量。该差异未预先给出正式可接受容差，因此 **不宣称数值准入通过**。

此前精度与注意力相关回归测试共 146 passed、2 skipped；它们不构成本轮候选在正式训练入口的 4 步连续与 2+2 checkpoint 恢复配对。文档隔离、稳定 Top-K、优化器状态、scheduler、RNG、数据位置及真实语料质量仍需逐项证明。跨精度和跨架构不要求位级一致，但需要事先固定误差与质量标准。

`torch.compile` / Graph 的代表 BF16 配置在匹配 20 次预热更新后末步 loss 接近；完整参数、梯度、AdamW 状态与断点续训尚未做逐项比较。FP16 动态 GradScaler Graph 在当前隔离基准标记 BLOCKED。
""",encoding="utf8")

(ROOT/"recommended_config.md").write_text(f"""# 正式配置建议与准入

**结论：暂不修改正式默认值。** 当前工作树的 Dense GQA-2、BF16、FA2 是可靠的性能参照；在 2048 token、batch 2 的合成完整步测试中为 {next(r['tokens_s'] for r in attention['rows'] if r['name']=='gqa-2'):,.0f} token/s。`torch.compile` 的独立 BF16 代表运行约 {runtime['rows'][0]['tokens_s']:,.0f} token/s，但其正式入口 Muon+AdamW、文档隔离、恢复与重编译验收未完成。不要将该数字当作正式训练收益预测。

GDN+QSA 连续 BF16 的 FLA + 本地路径有显著隔离吞吐收益；仅建议作为实验配置继续验证，不能据此替换 GQA-2 或改变正式默认配置。优化器状态保持现有精度；不启用未经验证的 BF16 状态、FP16 默认或步内权重缓存。显存优化优先用现有可选分块/重算选项做 A/B，再考虑算子修改。

准入还需：正式 Muon+AdamW、有效监督 token/s、3 轮 ABBA、512/1024/2048/4096 长度、文档隔离、数值门禁、4 步与 2+2 续训、长期质量及数据链路墙钟。当前没有可发布的预计收益。
""",encoding="utf8")

(ROOT/"rollback.md").write_text("""# 回滚说明

本轮没有修改正式模型、训练默认配置、Tokenizer、数据、checkpoint 格式或已有权重。隔离实验在 `experiments/performance/`，新结果在 `outputs/performance_audit/`；停止使用这些独立入口即可回到原训练流程。保留原始 JSON 作为审计证据，不删除用户文件。若未来将某项优化接入正式训练，应先保存原配置和 commit，并提供单独的开关及回滚测试。
""",encoding="utf8")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels=["默认","FLA+本地"]
    fig,ax=plt.subplots(figsize=(6,4))
    bars=ax.bar(labels,[a["tokens_s"],b["tokens_s"]],color=["#777777","#2277bb"])
    ax.set_ylabel("token/s")
    ax.set_title("GDN+QSA 完整训练步，3 轮 ABBA")
    for bar in bars: ax.text(bar.get_x()+bar.get_width()/2,bar.get_height(),f"{bar.get_height():,.0f}",ha="center",va="bottom")
    fig.tight_layout();fig.savefig(ROOT/"performance.png",dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,4))
    values=[med("default","peak_allocated_mib"),med("optimized","peak_allocated_mib")]
    bars=ax.bar(labels,values,color=["#777777","#2277bb"])
    ax.set_ylabel("peak allocated MiB")
    ax.set_title("GDN+QSA 完整训练步峰值显存")
    for bar in bars: ax.text(bar.get_x()+bar.get_width()/2,bar.get_height(),f"{bar.get_height():,.0f}",ha="center",va="bottom")
    fig.tight_layout();fig.savefig(ROOT/"memory.png",dpi=170);plt.close(fig)
except ImportError:
    if not (ROOT/"performance.png").exists() or not (ROOT/"memory.png").exists():
        (ROOT/"chart_blocked.txt").write_text("BLOCKED: matplotlib unavailable in benchmark environment\n")
print("wrote",ROOT)
