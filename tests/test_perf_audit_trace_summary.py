import json

from scripts.performance_audit.trace_summary import summarize


def test_gpu_trace_coverage_does_not_count_profiler_mirrors_or_overlap_twice(tmp_path):
    def event(name, category, start, duration, *, tid=1, correlation=None):
        return dict(ph="X", name=name, cat=category, ts=start, dur=duration, pid=0, tid=tid,
                    args={} if correlation is None else {"correlation": correlation})

    trace = tmp_path / "trace.json"
    trace.write_text(json.dumps(dict(traceEvents=[
        event("ProfilerStep#1", "user_annotation", 0, 100),
        event("ProfilerStep#1", "gpu_user_annotation", 5, 150, tid=7),
        event("audit.forward", "user_annotation", 0, 25),
        event("audit.forward", "gpu_user_annotation", 10, 40, tid=7),
        event("cudaLaunchKernel", "cuda_runtime", 2, 1, correlation=1),
        event("kernel", "kernel", 10, 40, tid=7, correlation=1),
        event("Memcpy HtoD", "gpu_memcpy", 30, 30, tid=8),
    ])), encoding="utf-8")
    report = summarize(trace)
    assert report["profile_window_ms"] == 0.1
    assert report["gpu_covered_in_window_ms"] == 0.05
    assert report["gpu_uncovered_in_window_ms"] == 0.05
    assert report["h2d_kernel_overlap_ms"] == 0.02
    assert report["gpu"]["cumulative_ms"] == 0.07
    assert report["gpu_by_launch_region"]["audit.forward"]["cumulative_ms"] == 0.04
    assert next(row for row in report["regions"]["top"] if row["name"] == "audit.forward")["count"] == 1
