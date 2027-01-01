"""Record weight-cast and GEMM operator costs in a full GQA training update."""

import json
from pathlib import Path

from experiments.performance.profile import profile_update
from scripts.bench_attention import build_case


def main():
    model, tokens, _, _ = build_case("gqa-2", 2048)
    model.configure_attention_backend("cuda", "fa2")
    loss, prof = profile_update(model, tokens, profile_memory=True)
    keys = ("aten::to", "aten::_to_copy", "aten::copy_", "aten::linear", "aten::mm", "aten::addmm")
    rows = [
        dict(
            name=e.key,
            count=e.count,
            cpu_self_us=e.self_cpu_time_total,
            cuda_self_us=e.self_device_time_total,
            cpu_memory_bytes=e.self_cpu_memory_usage,
            cuda_memory_bytes=e.self_device_memory_usage,
        )
        for e in prof.key_averages()
        if e.key in keys
    ]
    result = dict(loss=float(loss.detach()), rows=rows)
    Path("outputs/performance_audit/linear_profile.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
