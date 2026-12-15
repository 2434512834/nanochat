"""Print the compact tables used by the audit report from cloud result files."""

import json
from pathlib import Path
import sys


root = Path(sys.argv[1])
bench_path = root / "measured" / "bench.json"
bench = json.loads((bench_path if bench_path.is_file() else root / "bench.json").read_text())
print("config", bench["model_config"])
print("inputs", bench["fixed_batches_sha256"], bench["sft_supervised"], bench["sft_positions"], bench["sparse_capacity"])
for key in ("sparse_parity", "nonfinite_checkpoint", "finite_input_overflow"):
    print(key, bench[key])
for name, row in bench["benchmark"].items():
    metrics = row["median"]
    order = ("forward_gpu_ms", "backward_gpu_ms", "optimizer_gpu_ms", "step_wall_ms", "step_cpu_process_ms",
             "sync_tail_ms", "input_tokens_per_second", "forward_calls", "backward_calls")
    print(name, [round(metrics[key], 4) if key in metrics else None for key in order],
          "MiB", round(row["allocated_peak_bytes"] / 2**20, 2), "eval", row["evaluation"],
          "checkpoint", row.get("checkpoint"))
    print("phase process ms", {key: round(value, 3) for key, value in metrics.items() if "cpu_process" in key})
for name, row in bench["embedding"].items():
    print(name, row["embedding_weight_dtype"], row["moment_dtype"], "loss", row["losses"][0], row["losses"][-1],
          "bpb", row["eval"]["bpb"], "delta", row["weight_update_relative_l2"],
          "touched_delta", row["touched_weight_update_relative_l2"], "changed", row["touched_elements_changed_fraction"],
          "M1", row.get("embedding_m1_relative_l2_vs_C"), "M2", row.get("embedding_m2_relative_l2_vs_C"),
          "MiB", round(row["allocated_peak_bytes"] / 2**20, 2))
fp8 = json.loads((root / "fp8.json").read_text())
print("fp8", fp8["status"], fp8["shape_count_measured"], len(fp8["cases"]), fp8["eligible_module_count_measured"])
for variant in ("bf16", "fp8_eager", "fp8_compile"):
    print(variant, [(output, max(case["comparisons"][variant][output]["rms_relative"] for case in fp8["cases"]),
                     min(case["comparisons"][variant][output]["cosine"] for case in fp8["cases"]))
                    for output in ("forward", "grad_input", "grad_weight")])
for kind in ("saturated_fraction", "nonzero_underflow_fraction"):
    print(kind, max(stats[kind] or 0 for case in fp8["cases"] for stats in case["scale_diagnostics"].values()))
pairs_path = root / "kernel-pairs.json"
if pairs_path.is_file():
    pairs = json.loads(pairs_path.read_text())
    print("pairs pass", sum(row["within_limit"] for row in pairs["fp8_eager_vs_compile"]),
          len(pairs["fp8_eager_vs_compile"]))
    print("pairs worst", {name: max(row["errors"][name]["rms_relative"] for row in pairs["fp8_eager_vs_compile"])
                         for name in ("forward", "grad_input", "grad_weight")})
    print("Muon", [(row["shape"], *[row[key]["rms_relative"] for key in
                                   ("update_error", "momentum_error", "second_moment_error")])
                   for row in pairs["muon_bf16_vs_fp32"]])
    print("FP16", pairs["fp16_generic_scaler"])
