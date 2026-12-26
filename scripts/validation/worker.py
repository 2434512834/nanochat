"""Internal dispatcher. Each worker is disposable and owns a new result directory."""
from argparse import Namespace
from collections import Counter
from pathlib import Path
import random
import resource
import sys
import traceback
import xml.etree.ElementTree as ET

from . import preflight
from .reports import PROFILES, ROOT, STATUSES, read, save
from .runner import PATHS


def static(ctx):
    paths = set()
    for name in ("scripts", "nanochat", "tests", "data", "eval", "tasks", "experiments"):
        paths.update((ROOT / name).rglob("*.py"))
    issues = []
    for path in sorted(paths):
        try:
            compile(path.read_bytes(), str(path), "exec", dont_inherit=True)
        except (ValueError, SyntaxError) as exc:
            issues.append({"path": str(path), "reason": str(exc)})
    for path in PROFILES.parent.glob("*.json"):
        read(path)
    if not paths:
        raise ValueError("No Python modules discovered")
    return dict(status="FAIL" if issues else "PASS", failures=issues,
                metrics=dict(files=len(paths), failed=len(issues)))


def pytest_suite(ctx):
    import pytest
    groups = {}
    if ctx.module == "unit":
        files = sorted(str(p) for p in Path("tests").glob("test_validation_*.py"))
    elif ctx.module == "history":
        groups = read(PROFILES)["history"]
        files = [f"tests/test_{name}.py" for names in groups.values() for name in names]
    elif ctx.module == "regression":
        # With no explicit paths pytest discovers the repository's testpaths.
        files = []
    else:
        raise ValueError(f"Unknown suite: {ctx.module}")
    if not files and ctx.module != "regression":
        raise ValueError("Empty pytest selection")
    report = ctx.output / "junit.xml"
    args = [*files, "-q", "--disable-warnings", "-p", "no:cacheprovider", f"--junitxml={report}"]
    if not ctx.continue_on_error:
        args.append("-x")
    code = pytest.main(args)
    if not report.exists():
        raise RuntimeError(f"pytest exited without JUnit evidence: {code}")
    cases = ET.parse(report).findall(".//testcase")
    counts = Counter()
    failed = []
    for case in cases:
        kind = next((key for key in ("error", "failure", "skipped") if case.find(key) is not None), "passed")
        counts[kind] += 1
        if kind != "passed":
            failed.append(dict(case=case.attrib, type=kind, message=case.find(kind).get("message")))
    if code or not cases or counts["failure"] or counts["error"]:
        status = "FAIL"
    elif counts["skipped"]:
        status = "PARTIAL" if counts["passed"] else "SKIP"
    else:
        status = "PASS"
    save(ctx.output / "exceptions.json", {"cases": failed})
    return dict(status=status, metrics=dict(counts, total=len(cases), exit_code=int(code)), groups=groups,
                reason="See junit.xml and exceptions.json" if failed or code else "")


def dispatch(ctx):
    if ctx.module == "preflight":
        return preflight.run(ctx)
    if ctx.module == "static":
        return static(ctx)
    if ctx.module in ("unit", "history", "regression"):
        return pytest_suite(ctx)
    if ctx.module in ("architecture", "numerics", "inference", "attention"):
        from . import model
        return getattr(model, ctx.module)(ctx)
    if ctx.module in ("lifecycle", "resume"):
        from . import training
        return getattr(training, ctx.module)(ctx)
    if ctx.module in ("context", "native-context"):
        from . import context
        return context.native(ctx) if ctx.module == "native-context" else context.run(ctx)
    if ctx.module == "capability":
        from . import capability
        return capability.run(ctx)
    if ctx.module == "stability":
        from . import stability
        return stability.run(ctx)
    if ctx.module == "acceptance":
        from . import acceptance
        return acceptance.run(ctx)
    raise ValueError(f"Unknown validation module {ctx.module}")


def execute(ctx):
    if ctx.module in {"static", "preflight"}:
        return dispatch(ctx)
    try:
        resources = preflight.check_resources(ctx)
    except RuntimeError as exc:
        return dict(status="BLOCKED", metrics={}, reason=str(exc))
    needs_model = (ctx.module not in ("capability", "stability")
                   or (ctx.module == "capability" and ctx.checkpoint and not ctx.answers)
                   or (ctx.module == "stability" and ctx.start_training))
    if needs_model:
        import torch
        import numpy as np
        try:
            resources.update(preflight.inspect_hardware(ctx))
        except RuntimeError as error:
            return dict(status="BLOCKED", metrics={}, reason=str(error))
        random.seed(ctx.seed)
        np.random.seed(ctx.seed)
        torch.manual_seed(ctx.seed)
        if ctx.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
    result = dispatch(ctx)
    if result["status"] not in STATUSES or not isinstance(result["metrics"], dict):
        raise ValueError("Invalid result schema")
    if result["status"] == "PASS" and result.get("pending_integration"):
        result["status"] = "PARTIAL"
    result["resources"] = resources
    if needs_model and ctx.device == "cuda":
        # Child benchmarks and per-length sweeps reset their own allocator counters.
        peaks = [torch.cuda.max_memory_allocated(), result["metrics"].get("child_peak_cuda_bytes") or 0]
        if ctx.module == "attention":
            peaks.extend(row.get("peak_allocated_bytes") or 0 for row in result["cases"])
        if ctx.module == "context":
            peaks.extend(row.get("peak_cuda_bytes") or 0 for row in result["lengths"])
        result["peak_cuda_bytes"] = max(peaks)
        resources["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    return result


def main(directory):
    raw = read(directory / "request.json")
    for key in (*PATHS, "output"):
        if raw[key]:
            raw[key] = Path(raw[key])
    ctx = Namespace(**raw)
    if directory != ctx.output:
        raise ValueError("Mismatched attempt directory")
    try:
        result = execute(ctx)
    except Exception as exc:
        traceback.print_exc()
        blocked = isinstance(exc, (FileNotFoundError, ImportError, NotImplementedError))
        result = dict(status="BLOCKED" if blocked else "FAIL", metrics={},
                      reason=f"{type(exc).__name__}: {exc}")
    proc = resource.getrusage(resource.RUSAGE_SELF)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    result.update(cpu_seconds=proc.ru_utime + proc.ru_stime + children.ru_utime + children.ru_stime,
                  self_max_rss_bytes=proc.ru_maxrss * 1024)
    save(directory / "result.json", result)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
