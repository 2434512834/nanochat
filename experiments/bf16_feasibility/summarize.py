"""Aggregate completed and failed runs, then render reproducible plots and report."""

import argparse
import csv
import json
import statistics
from pathlib import Path

from .evidence import data_identity, digest, read, validate_result, verified_replays

def mean(values):
    values = list(values)
    return statistics.mean(values) if values else None


def plots(rows, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    for row in rows:
        for axis, metric, label in zip(axes, ("train_loss", "validation_loss"), ("Train loss", "Validation loss")):
            samples = [(p["step"], p[metric]) for p in row.get("history", []) if metric in p]
            if samples:
                x, y = zip(*samples)
                axis.plot(x, y, label=row["arm"], linewidth=1.35)
            axis.set(xlabel="Optimizer step", ylabel="Cross entropy (nats)", title=label)
            axis.grid(alpha=.2)
    axes[1].legend(ncols=2, fontsize=8)
    fig.savefig(output / "loss_comparison.png", dpi=160)
    plt.close(fig)

    names = [r["arm"] for r in rows if "storage" in r]
    active = [r for r in rows if "storage" in r]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    bottom = [0.0] * len(active)
    for key, label in (("weight_bytes", "Parameters"), ("gradient_bytes", "Gradients"),
                       ("optimizer_bytes", "Optimizer state")):
        size = [r["storage"][key] / 2 ** 20 for r in active]
        axes[0].bar(names, size, bottom=bottom, label=label)
        bottom = [a + b for a, b in zip(bottom, size)]
    axes[0].set(ylabel="MiB", title="Persistent training tensors")
    axes[0].legend(fontsize=8)
    axes[1].bar(names, [r.get("peak_training_allocated_bytes", 0) / 2 ** 20 for r in active])
    axes[1].set(ylabel="MiB", title="Peak CUDA allocated")

    for axis in axes:
        axis.tick_params(axis="x", labelrotation=35)
        axis.grid(axis="y", alpha=.2)
    fig.savefig(output / "memory_comparison.png", dpi=160)
    plt.close(fig)


def summarize(config, output, *, data_dir=None, report_output=None):
    source = output
    output = report_output or output
    output.mkdir(parents=True, exist_ok=True)
    data = data_identity(data_dir) if data_dir is not None else None
    runs = []
    for arm in config["arms"]:
        path = source / arm / "result.json"
        if path.is_file():
            try:
                row = read(path)
                if row["status"] == "complete":
                    if data is None:
                        raise ValueError("Verified dataset is required to qualify the result")
                    validate_result(row, config, data, arm)
                elif row["arm"] != arm:
                    raise ValueError("Result arm differs from its directory")
            except (KeyError, TypeError, ValueError, AttributeError) as error:
                row = {"arm": arm, "status": "unverified", "error": str(error)}
            runs.append(row)
    baseline = next((r for r in runs if r["arm"] == "A" and r["status"] == "complete"), None)
    for row in runs:
        physical = row.get("storage", {})
        weights = physical.get("weights", {})
        weight_count = sum(weights.values())
        if weight_count:
            row["bf16_parameter_fraction"] = weights.get("torch.bfloat16", 0) / weight_count
            row["fp32_parameter_fraction"] = weights.get("torch.float32", 0) / weight_count
        u = [x for x in row.get("history", []) if "zero_update_ratio" in x]
        row["mean_zero_update_ratio"] = mean(x["zero_update_ratio"] for x in u)
        row["mean_zero_update_nonzero_grad_ratio"] = mean(x["zero_update_nonzero_grad_ratio"] for x in u)
        row["mean_gpu_utilization_percent"] = mean(x["gpu_utilization_percent"] for x in row.get("history", [])
                                                   if x.get("gpu_utilization_percent") is not None)
        row["comparable_best_validation_loss"] = min((x["validation_loss"] for x in row.get("history", [])
                                                      if 0 < x["step"] <= config["steps"] and "validation_loss" in x),
                                                     default=None)
        if baseline and row["status"] == "complete":
            row["best_val_delta_vs_a"] = row["best_validation_loss"] - baseline["best_validation_loss"]
            row["common_budget_val_delta_vs_a"] = (row["comparable_best_validation_loss"] -
                                                    baseline["comparable_best_validation_loss"])
            if baseline["comparable_best_validation_loss"] > 0:
                row["common_budget_val_relative_vs_a"] = (row["comparable_best_validation_loss"] /
                                                           baseline["comparable_best_validation_loss"] - 1)
    tests_path = source / "tests_verification.json"
    tests = read(tests_path) if tests_path.is_file() else {}
    counters = tests.get("counters")
    log = source / "tests.log"
    tests_status = (data is not None and tests.get("config") == config and tests.get("data") == data
                    and tests.get("suite") == "bf16-precision-v2"
                    and type(tests.get("exit_code")) is int and tests["exit_code"] == 0
                    and isinstance(counters, dict) and type(counters.get("tests_run")) is int
                    and counters["tests_run"] > 0
                    and all(type(counters.get(key)) is int and counters[key] == 0
                            for key in ("skipped", "failures", "errors"))
                    and log.is_file() and tests.get("log_sha256") == digest(log))
    resume_path = source / "resume_verification.json"
    replay = read(resume_path) if resume_path.is_file() else []
    eligible = {row["arm"]: row for row in runs if row["status"] == "complete"}
    verified = verified_replays(replay, eligible, source)
    replay_passed = set(verified) == set(config["arms"])
    valid = [r for r in runs if r["arm"] != "A" and r["status"] == "complete"]
    winner = min(valid, key=lambda r: r["comparable_best_validation_loss"], default=None)
    neutral = next((r for r in valid if r["arm"] == "P"), None)
    limit = config["acceptable_val_gap_fraction"]
    complete = len(runs) == len(config["arms"]) and all(r["status"] == "complete" for r in runs)
    status = "INCOMPLETE"
    if baseline and winner and complete and tests_status and replay_passed:
        limit_val = (1 + limit) * baseline["comparable_best_validation_loss"]
        stable_fit = lambda row: (row is not None and row["comparable_best_validation_loss"] <= limit_val
                                  and row.get("overfit_at_3000")
                                  and row["nan_events"] == row["inf_events"] == row["parameter_anomaly_events"] == 0)
        status = ("PASS" if stable_fit(neutral) else
                  "CONDITIONAL PASS" if any(stable_fit(r) for r in valid) else "FAIL")
    if status == "INCOMPLETE":
        winner = None
    (output / "results.json").write_text(json.dumps({"status": status, "winner_common_budget": winner["arm"] if winner else None,
                                                     "tests_passed": tests_status, "verified_replays": sorted(verified),
                                                     "config": config, "runs": runs},
                                                    indent=2, allow_nan=False) + "\n")
    keys = ("arm", "status", "steps", "lr_scale", "sr", "comparable_best_validation_loss", "common_budget_val_delta_vs_a",
            "common_budget_val_relative_vs_a", "bf16_parameter_fraction", "fp32_parameter_fraction",
            "best_validation_loss", "best_step", "final_validation_loss", "final_train_loss", "overfit_at_3000",
            "mean_zero_update_ratio", "mean_zero_update_nonzero_grad_ratio", "tokens_per_second", "mean_step_seconds",
            "mean_gpu_utilization_percent", "peak_training_allocated_bytes", "activation_forward_proxy_bytes",
            "wall_seconds", "loss_spikes", "nan_events", "inf_events", "parameter_anomaly_events", "failed_step", "failed_phase")
    with (output / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(runs)

    def fmt(value):
        return "未完成" if value is None else f"{value:.4f}"

    bf16_arithmetic = config.get("optimizer_arithmetic") == "bf16"
    arithmetic = ("A 调用原生 MuonAdamW。其余组的权重、梯度、矩以及优化器浮点中间张量"
                  "均为 BF16。矩阵乘与归约由 PyTorch/CUDA 实现，内部累加精度依底层内核。"
                  "SR 用 BF16 TwoSum 恢复加法舍入余量，在相邻 BF16 数值间抽样。"
                  "乘除、开方和归约仍采用默认舍入。Loss 独立使用原生混合精度计算。"
                  if bf16_arithmetic else
                  "A 调用原生 MuonAdamW。其他组使用同样的 Muon/AdamW 参数分组和内核，"
             "模型参数、梯度和优化器矩持久存储为 BF16。优化器逐组使用 FP32 临时张量计算候选值，"
                  "Muon 正交化仍为 BF16。FP32 loss、归约、临时张量和部分模型缓冲不计入持久参数精度。")
    lines = ["# Nanochat BF16 训练精度实验", "", f"结论 **{status}**。", "", arithmetic, "",
             "C 按指示排除。P 是 1× 学习率的纯 BF16 就近舍入对照，用来识别 SR 的贡献。"
             "一开始即采用固定学习率，各组使用相同的调度形状和 batch 顺序。", "",
             "以第 1–3000 步的最佳验证 loss 选择组，避免延长训练的组得到额外选择机会。"
             f"实验事前采用相对 A 不超过 {limit:.0%} 的验证 loss 差距，并要求有限值检查、快速拟合和恢复测试通过。"
             "快速拟合定义为第 3000 步训练 loss 不高于 1.25 且验证与训练差至少 0.35 nats。", "",
             "| 组 | 步数 | 第 3000 步前最佳验证 | 最终验证 | 最终训练 | 有梯度但权重零更新比例 |",
             "|---|---:|---:|---:|---:|---:|"]
    for r in runs:
        lines.append(f"| {r['arm']} | {r.get('steps', 0)} | {fmt(r['comparable_best_validation_loss'])} | "
                     f"{fmt(r.get('final_validation_loss'))} | {fmt(r.get('final_train_loss'))} | "
                     f"{fmt(r['mean_zero_update_nonzero_grad_ratio'])} |")
    lines += ["", f"自动化测试通过状态为 {tests_status}。正式 checkpoint 的下一步回放核验通过 "
              f"{len(verified)}/{len(config['arms'])} 组。", ""]
    if winner and baseline:
        lines.append(f"纯 BF16 组在共同预算下验证 loss 最低的是 **{winner['arm']}**，"
                     f"与 A 的差值为 {winner['common_budget_val_delta_vs_a']:+.4f} nats。")
        a_mem = sum(baseline["storage"][k] for k in ("weight_bytes", "gradient_bytes", "optimizer_bytes"))
        b_mem = sum(winner["storage"][k] for k in ("weight_bytes", "gradient_bytes", "optimizer_bytes"))
        lines.append(f"A 的持久训练张量占用 {a_mem / 2**20:.2f} MiB，{winner['arm']} 为 {b_mem / 2**20:.2f} MiB，"
                     f"减少 {1-b_mem/a_mem:.1%}。峰值另外包含 FP32 临时张量、SDPA 工作区和诊断复制。")
    lookup = {r["arm"]: r for r in runs if r["status"] == "complete"}
    metric = "comparable_best_validation_loss"
    if ("P" in lookup and "B" in lookup
            and all(lookup[key]["mean_zero_update_nonzero_grad_ratio"] is not None for key in ("P", "B"))):
        plain, sr = lookup["P"], lookup["B"]
        lines.append(f"固定 1× 学习率时，SR 相对就近舍入的最佳验证 loss 差为 "
                     f"{sr[metric] - plain[metric]:+.4f} nats，有梯度但未改变权重的比例分别为 "
                     f"{sr['mean_zero_update_nonzero_grad_ratio']:.1%} 和 "
                     f"{plain['mean_zero_update_nonzero_grad_ratio']:.1%}。")
    for prefix, comparator in (("F", "P"), ("B+F", "B")):
        candidates = [r for name, r in lookup.items() if name.startswith(prefix)]
        if comparator in lookup and candidates:
            best = min(candidates, key=lambda r: r[metric])
            lines.append(f"{prefix} 系列的最低共同预算验证 loss 出现在 {best['arm']}。"
                         f"相对 {comparator} 的变化为 {best[metric] - lookup[comparator][metric]:+.4f} nats。")
    if winner and baseline:
        a_peak = baseline.get("peak_training_allocated_bytes", 0)
        b_peak = winner.get("peak_training_allocated_bytes", 0)
        if a_peak:
            lines.append(f"A 与 {winner['arm']} 的训练峰值 CUDA allocated 分别为 "
                         f"{a_peak / 2**20:.2f} 和 {b_peak / 2**20:.2f} MiB，变化 {b_peak/a_peak-1:+.1%}。")
    lines += ["", "一阶矩和二阶矩的存储精度经过实测。实验能定位纯 BF16 存储的整体效果，"
              "优化器矩精度与权重存储精度的独立因果效应仍需专门的消融。"
              "本轮结果适用于继续评估，正式 BASE 迁移仍需更大语料、多种子和生产算子验证。"]
    lines += ["", ("SR 统计记录了选择相邻值的实际次数和期望次数。" if bf16_arithmetic else
                   "SR 统计记录了写回时实际远离零的次数和按概率计算的期望次数。") +
              "零更新比例对每 50 步的实测更新抽样。GPU 利用率为每次验证后的瞬时采样，"
              "激活指标是前向峰值增量的代理值。", "",
              "单 GPU、单总体种子及单一小语料。训练 loss 回落与留出集差距可检验快速拟合；"
              "生产迁移、跨 GPU 一致性和长程稳定性仍需独立验证。"]
    failures = [r for r in runs if r["status"] != "complete"]
    if failures:
        lines += ["", "未完成项目"] + [f"- {r['arm']}，第 {r.get('failed_step', '?')} 步，{r.get('error', r['status'])}"
                                       for r in failures]
    (output / "EXPERIMENT_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    plots(runs, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--report-output", type=Path)
    args = parser.parse_args()
    summarize(json.loads(args.config.read_text()), args.output,
              data_dir=args.data, report_output=args.report_output)
