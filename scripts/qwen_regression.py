"""Run independent Qwen regression stages and retain evidence even on failure."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

from scripts.qwen_eval_cases import compare_runs, training_metrics

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ["tests/test_qwen_regression.py", "tests/test_qwen_runtime.py", "tests/test_qwen_fixes.py",
          "tests/test_qwen_optimizations.py", "tests/test_chat_rl_entry_smoke.py",
          "tests/test_training_config.py", "tests/test_offline_preflight.py"]


def pytest_result(xml):
    cases = list(ET.parse(xml).iter("testcase"))
    failed = [f"{c.get('classname')}.{c.get('name')}" for c in cases
              if c.find("failure") is not None or c.find("error") is not None]
    skipped = sum(c.find("skipped") is not None for c in cases)
    return dict(total=len(cases), passed=len(cases)-skipped-len(failed), failed=failed, skipped=skipped)


def report(output, stages):
    quality = {}
    for path in sorted(output.glob("quality-*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        row.pop("rows")
        quality[path.stem[8:]] = row
    for row in quality.values():
        row["warnings"] = []
        reference = quality.get("bf16-none")
        if reference and (row["data_hash"], row["revision"]) == (reference["data_hash"], reference["revision"]):
            if row["correct"] < reference["correct"]:
                row["warnings"].append("答对题数低于 BF16")
            if row["test_ppl"] > reference["test_ppl"]:
                row["warnings"].append("PPL 高于 BF16")
        base = quality.get(row["mode"] + "-none")
        if row["policy"] == "none" or not base:
            continue
        if (row["data_hash"], row["revision"]) == (base["data_hash"], base["revision"]):
            row["delta"] = {k: row[k] - base[k] for k in ("correct", "test_ppl", "allocated_bytes")}
            if row["delta"]["correct"] < 0 or row["delta"]["test_ppl"] > 0:
                row["warnings"].append("相对未保护配置存在指标退化")
    diagnostics = {}
    for path in [*sorted(output.glob("cache-*.json")), *sorted(output.glob("layers-*.json")),
                 *sorted(output.glob("kd-*.json")), output / "grpo.json", output / "stress.json",
                 output / "retrieval.json"]:
        if path.exists():
            diagnostics[path.stem] = json.loads(path.read_text(encoding="utf-8"))
    result = dict(stages=stages, quality=quality, diagnostics=diagnostics)
    (output / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False),
                                         encoding="utf-8")
    lines = ["# Qwen3-0.6B 回归结果", ""]
    for name, stage in stages.items():
        status = "通过" if stage["ok"] else "失败"
        if "total" in stage:
            status += f"（通过 {stage['passed']}/{stage['total']}，跳过 {stage['skipped']}）"
        lines.append(f"- [{name}]({name}.log) {status}")
        lines.extend(f"  - `{item}`" for item in stage.get("failed", []))
        if "error" in stage:
            lines.append("  - " + stage["error"])
        if "steps" in stage:
            lines.append(f"  - 已检查 {stage['steps']} 步，末步损失 {stage['last_loss']:.6f}")
        if "changed_steps" in stage:
            first = stage["first_difference"] or "无"
            lines.append(f"  - 与基线不同的步数 {stage['changed_steps']}，首次差异 {first}")
    if quality:
        lines.extend(["", "|配置|按要求答对 /96|加法末数 /24|测试 PPL|模型加载增量 MiB|",
                      "|---|---:|---:|---:|---:|"])
        for tag, row in quality.items():
            lines.append(f"|[{tag}](quality-{tag}.json)|{row['correct']}|{row['sum_last_number']}|"
                         f"{row['test_ppl']:.2f}|{row['allocated_bytes']/2**20:.1f}|")
        lines.append("")
        for tag, row in quality.items():
            if row["warnings"]:
                lines.append(f"- {tag} 提醒，" + "，".join(row["warnings"]) + "。")
            if "delta" in row:
                diff = row["delta"]
                lines.append(f"- {tag} 对比同精度原配置，答对题数 {diff['correct']:+d}，"
                             f"PPL {diff['test_ppl']:+.2f}，已分配显存 {diff['allocated_bytes']/2**20:+.1f} MiB。")
    if "grpo" in diagnostics:
        g = diagnostics["grpo"]
        lines.extend(["", f"GRPO 完成 {g['steps']} 步，共采样 {g['groups']} 组，跳过 {g['skip_rate']:.2%}。"])
    if "retrieval" in diagnostics:
        r = diagnostics["retrieval"]
        lines.append(f"\n长文精确检索 {r['correct']}/{len(r['rows'])}。")
    if "stress" in diagnostics:
        stress = diagnostics["stress"]
        samples = stress["samples"]
        delta = samples[-1]["allocated"] - samples[0]["allocated"]
        lines.append(f"\n连续请求 {stress['requests']} 次，首尾已分配显存差 {delta} 字节。")
        if stress.get("growth"):
            lines.append(f"显存增长超过 8 MiB 的指标及增长字节数 {stress['growth']}。")
    for tag, data in diagnostics.items():
        if tag.startswith("layers-"):
            a, b = data["none"], data["auto"]
            lines.append(f"\n{tag} 自动保护前后，逐层相对误差中位数 {a['error']:.2%} → {b['error']:.2%}，"
                         f"隐藏状态梯度余弦中位数 {a['cosine']:.3f} → {b['cosine']:.3f}。")
        if tag.startswith("kd-") and data:
            lines.append(f"\n{tag} 完成 {len(data)} 次更新，末步 KL {data[-1]['kl']:.5f}，"
                         f"学习率 {data[-1]['lr']:.2g}。")
        if tag.startswith("cache-"):
            lines.append(f"\n{tag} 的批量首选 token 变化 {data['batch_changes']}/64，"
                         f"静态与动态生成一致性 {data['same_dynamic']}。")
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New directory, never overwritten")
    parser.add_argument("--native-python", default=sys.executable, help="Python with native nanochat dependencies")
    parser.add_argument("--fa3", action="store_true", help="Check cached FA3 imports in the native environment")
    parser.add_argument("--data", type=Path, help="LCCC directory. Enables offline Qwen/CUDA integration tests")
    parser.add_argument("--long", action="store_true", help="100 GRPO steps, 10k requests and 12k training steps")
    parser.add_argument("--baseline", type=Path, help="Previous long run with runMODE/metrics-0.jsonl")
    args = parser.parse_args(argv)
    if args.baseline and not args.long:
        parser.error("--baseline requires --long")
    if args.long and not args.data:
        parser.error("--long requires --data")
    if args.data:
        args.data = args.data.resolve()
        for split in (["test", "train", "valid"] if args.long else ["test", "valid"]):
            if not (args.data / f"LCCC-base_{split}.json").is_file():
                parser.error(f"Missing LCCC {split} file in {args.data}")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, HF_HUB_OFFLINE="1", NANOCHAT_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
               WANDB_MODE="disabled", QWEN_REGRESSION_DIR=str(output), QWEN_REGRESSION_DATA=str(args.data),
               QWEN_REGRESSION_STEPS="100" if args.long else "3", NANOCHAT_TEST_FA3_RELOAD="1",
               QWEN_STRESS_REQUESTS="10000" if args.long else "64")
    stages = {}

    def run(name, cmd, *, steps=None):
        stage = stages[name] = dict(ok=False)
        print(f"Running {name}", flush=True)
        try:
            with (output / f"{name}.log").open("x") as log:
                code = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
            stage["returncode"] = code
            if steps is None:
                stage.update(pytest_result(output / f"{name}.xml"))
                stage["ok"] = code == 0 and stage["passed"] > 0 and not stage["failed"] and not stage["skipped"]
            elif code == 0:
                relative = Path(f"run{name}") / "metrics-0.jsonl"
                metrics = training_metrics(output / relative, steps)
                stage.update(steps=steps, last_loss=metrics[-1]["loss"])
                if args.baseline:
                    stage.update(compare_runs(metrics, training_metrics(args.baseline / relative, steps)))
                stage["ok"] = True
        except (OSError, ValueError, TypeError, KeyError, ET.ParseError) as exc:
            stage["error"] = str(exc)
        report(output, stages)

    def tests(name, python, files):
        run(name, [python, "-m", "pytest", "-p", "no:cacheprovider", "-v", "--tb=short",
                   f"--junitxml={output / name}.xml", *files])

    tests("native", args.native_python, NATIVE)
    if args.fa3:
        tests("fa3", args.native_python, ["tests/test_fa3_reload.py"])
    if args.data:
        tests("live", sys.executable, ["tests/test_qwen_live.py"])
    if args.long:
        for mode, steps, flags in [("bf16", 5000, ["--cuda-graph"]),
                                   ("fp8", 5000, ["--cuda-graph", "--triton-cast"]),
                                   ("nf4", 1000, []), ("fp4", 1000, [])]:
            run(mode, [sys.executable, "-m", "scripts.qwen_train", "--data", args.data, "--mode", mode,
                       "--output", output / f"run{mode}", "--steps", str(steps), "--train-batches",
                       str(steps), "--benchmark", *flags], steps=steps)
    print(output / "summary.md")
    return int(any(not stage["ok"] for stage in stages.values()))


if __name__ == "__main__":
    sys.exit(main())
