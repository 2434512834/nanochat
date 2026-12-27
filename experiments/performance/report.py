"""Render the performance audit using benchmark evidence captured at measurement time."""

import argparse
import hashlib
import math
from pathlib import Path
import platform
import statistics
import subprocess

from nanochat.training_routes.admission import parse_training_row
from nanochat.run_identity import _write_json_atomic


class FailedMeasurement(ValueError):
    pass


def capture_environment():
    import torch
    from nanochat.run_identity import source_fingerprint

    def command(*args):
        try:
            return subprocess.check_output(args, stderr=subprocess.DEVNULL,
                                           text=True, timeout=5).strip() or None
        except (OSError, subprocess.SubprocessError):
            return None

    cuda = torch.cuda.is_available()
    device = torch.cuda.current_device() if cuda else None
    return {
        "git_head": command("git", "rev-parse", "HEAD"),
        "branch": command("git", "branch", "--show-current"),
        "remote_tracking_main": command("git", "rev-parse", "--verify", "refs/remotes/origin/main"),
        "source_fingerprint": source_fingerprint(Path.cwd())["sha256"],
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device) if cuda else None,
        "compute_capability": list(torch.cuda.get_device_capability(device)) if cuda else None,
        "vram_bytes": torch.cuda.get_device_properties(device).total_memory if cuda else None,
        "visible_gpu_driver_query": command("nvidia-smi", "--query-gpu=uuid,driver_version",
                                            "--format=csv,noheader") if cuda else None,
        "platform": platform.platform(),
    }


def read_evidence(path):
    raw = path.read_bytes()
    return parse_training_row(raw), hashlib.sha256(raw).hexdigest()


def validate_abba(report):
    config = report["config"]
    rounds, warmup, steps = (config[key] for key in ("rounds", "warmup", "steps"))
    if (any(type(value) is not int for value in (rounds, warmup, steps))
            or rounds < 3 or warmup < 5 or steps < 20):
        raise ValueError("Incomplete ABBA measurement protocol")
    rows = report["rows"]
    if any(row.get("status") == "FAIL" for row in rows):
        raise FailedMeasurement("An ABBA observation failed numerical validation")
    order = ["default", "optimized", "optimized", "default"] * rounds
    if [row["label"] for row in rows] != order:
        raise ValueError("ABBA observations do not match the measured schedule")
    for row in rows:
        for flag in ("loss_finite", "gradients_finite", "parameters_finite"):
            if row.get(flag) is False:
                raise FailedMeasurement(f"ABBA {row['label']} failed {flag}")
            if row.get(flag) is not True:
                raise ValueError(f"ABBA {row['label']} lacks {flag}")
        if (len(row["samples_gpu_ms"]) != steps or not all(
                type(value) in (float, int) and math.isfinite(value) and value > 0
                for value in [row["wall_step_ms"], row["tokens_s"], *row["samples_gpu_ms"]])):
            raise ValueError("ABBA observation has missing or invalid timings")
    if any(row.get("trial") is not None and row["trial"] != index
           for index, row in enumerate(rows)):
        raise ValueError("ABBA trial identities must follow the recorded order")
    if any(row.get("seed") is not None and row["seed"] != config.get("seed") for row in rows):
        raise ValueError("ABBA arm seed differs from the shared configuration")
    summary = {}
    for label in ("default", "optimized"):
        points = [row for row in rows if row["label"] == label]
        summary[label] = {
            "tokens_s": statistics.median(row["tokens_s"] for row in points),
            "peak_allocated_mib": statistics.median(row["peak_allocated_mib"] for row in points),
        }
    return summary


def render(source, output, supplemental):
    if source.resolve() == output.resolve():
        raise ValueError("Generated reports require a separate directory from raw evidence")
    files = {
        "abba": source / "gdn_qsa_abba.json",
        "factorial": source / "gdn_qsa_factorial.json",
        "profile_default": source / "profile_default.json",
        "profile_optimized": source / "profile_optimized.json",
        "linear": source / "linear_profile.json",
        "precision": supplemental / "precision_performance_report.json",
        "attention": supplemental / "attention_performance_report.json",
        "runtime_compile": supplemental / "runtime_compile_report.json",
    }
    inputs, datasets, unreadable = {}, {}, {}
    for name, path in files.items():
        if path.is_file():
            try:
                datasets[name], checksum = read_evidence(path)
                inputs[name] = {"path": str(path.resolve()), "sha256": checksum}
            except (ValueError, OSError) as error:
                unreadable[name] = str(error)
    abba = datasets.get("abba", {})
    summary, reason = {}, None
    try:
        summary = validate_abba(abba)
        abba_status = "MEASURED"
    except FailedMeasurement as error:
        abba_status, reason = "FAIL", str(error)
    except (KeyError, TypeError, ValueError) as error:
        abba_status, reason = "INCOMPLETE", unreadable.get("abba", str(error))
    env = abba.get("measurement_environment") or {
        key: abba.get(key) for key in ("gpu", "torch", "cuda", "git_head", "remote_tracking_main",
                                       "source_fingerprint", "visible_gpu_driver_query")
    }
    status = dict(
        environment="RECORDED" if abba.get("measurement_environment") else "PARTIAL",
        gdn_qsa_abba=abba_status,
        factor_experiment="DIAGNOSTIC" if "factorial" in datasets else "MISSING",
        profiler="DIAGNOSTIC" if {"profile_default", "profile_optimized"} <= datasets.keys() else "MISSING",
        training_parity_and_resume="UNVERIFIED",
        production_promotion="UNVERIFIED",
    )
    differences = [row.get("vs_default", {}) for row in abba.get("rows", []) if row.get("label") == "optimized"] if summary else []
    parity = {key: max(row[key] for row in differences) for key in
              ("loss_abs", "gradient_max_abs", "gradient_rel_l2", "parameter_after_first_max_abs")
              if differences and all(type(row.get(key)) in (int, float) and math.isfinite(row[key])
                                     for row in differences)}
    config = abba.get("config", {})
    output.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(output / "results.json", {
        "environment": env, "inputs": inputs, "stages": status, "protocol": config,
        "summary": summary or None, "first_update_numeric_differences": parity, "reason": reason,
        "unreadable_inputs": unreadable,
    })

    def write(name, lines):
        (output / name).write_text("\n".join(lines) + "\n", encoding="utf-8")

    write("repository_audit.md", [
        "# 性能实验档案", "",
        *[f"- {key} `{value if value is not None else '未记录'}`" for key, value in env.items()],
        "", "以下 SHA-256 绑定报告使用的输入文件。",
        *[f"- {key} `{item['sha256']}` · `{item['path']}`" for key, item in inputs.items()],
    ])
    write("experiment_summary.md", [
        "# 完整训练步抽样", "",
        (f"共 {config['rounds']} 轮 ABBA，每行预热 {config['warmup']} 步并计时 {config['steps']} 步。"
         if summary else f"{abba_status} · {reason}"),
        "", "| 路径 | 中位 token/s | 峰值显存中位数 MiB |", "|---|---:|---:|",
        *[f"| {label} | {row['tokens_s']:,.0f} | {row['peak_allocated_mib']:,.1f} |"
          for label, row in summary.items()],
        "", *[f"- {key} · {value}" for key, value in status.items()],
    ])
    write("numerical_parity.md", [
        "# 首步数值差异", "", *[f"- {key} · {value:.8g}" for key, value in parity.items()],
        "", "正式训练的预注册容差、完整更新和 4 对 2+2 续训仍需独立证据。",
    ])
    write("recommended_config.md", [
        "# 正式配置准入", "", "当前证据覆盖隔离基准中的 GDN+QSA 路径。正式训练配置待独立验收。",
    ])
    write("rollback.md", [
        "# 报告回滚", "", "原始基准数据与生成报告位于不同目录。清理派生报告后可从同一组原始输入重新生成。",
    ])

    if not summary:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        write("chart_blocked.txt", ["matplotlib unavailable"])
        return
    for field, name, label in (("tokens_s", "performance", "Tokens/s"),
                               ("peak_allocated_mib", "memory", "Peak allocated MiB")):
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(list(summary), [item[field] for item in summary.values()])
        ax.set_ylabel(label)
        fig.tight_layout()
        fig.savefig(output / f"{name}.png", dpi=170)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("outputs/performance_audit"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--supplemental", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    render(args.source, args.output or args.source / "report", args.supplemental)


if __name__ == "__main__":
    main()
