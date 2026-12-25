"""One process group per module, immutable attempt directories, resumable journal."""
import fcntl
import importlib.metadata
import os
import platform
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

from .generation import selection
from .reports import (ROOT, SCHEMA, STATUSES, digest, load_report, overall, publish, read,
                      save, sha256, source_id)

PATHS = ("checkpoint", "tokenizer", "dataset", "evidence", "answers", "compare_answers",
         "train_data", "events", "suite", "recover")
CONTROL = {"output", "compare", "summary", "dry_run", "continue_on_error", "resume"}


def inputs(settings):
    files = {}
    for name in PATHS:
        if not settings.get(name):
            continue
        path = Path(settings[name])
        paths = [path]
        if path.is_dir():
            exts = {".parquet"} if name == "dataset" else {".json", ".jsonl", ".pt", ".parquet", ".txt"}
            paths = [p for p in path.rglob("*") if p.suffix in exts and p.is_file()]
        elif name == "checkpoint" and path.is_file():
            # Invalid metadata must reach the worker, where rejection has a report and log.
            try:
                directory, step = selection(path)
                meta = directory / f"meta_{step:06d}.json"
                paths += [meta]
                binding = read(meta)["tokenizer"]["sha256"]
            except (FileNotFoundError, KeyError, TypeError, ValueError):
                binding = None
            if isinstance(binding, str) and re.fullmatch("[0-9a-f]{64}", binding):
                paths += [directory / "tokenizers" / (binding + ".json")]
        elif name in ("answers", "compare_answers"):
            paths.append(Path(str(path) + ".meta.json"))
        elif name == "events":
            paths.append(path.with_name("manifest.json"))
        files[name] = {str(p): sha256(p) if p.is_file() else None for p in paths}
    files["reports"] = {str(p): sha256(Path(p)) for p in settings.get("reports", [])}
    return digest(files)


def environment(ctx):
    env = os.environ.copy()
    for key in ("WORLD_SIZE", "RANK", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "NANOCHAT_RUN_ID",
                "NANOCHAT_TRIAL_RESULT", "NANOCHAT_GRID_CHUNK", "NANOCHAT_DATASET_SHA256"):
        env.pop(key, None)
    env.update(NANOCHAT_OFFLINE="1", HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", WANDB_MODE="offline", UV_OFFLINE="1",
               PYTHONHASHSEED=str(ctx["seed"]), PYTHONDONTWRITEBYTECODE="1",
               NANOCHAT_VALIDATION_VRAM_GIB=str(ctx["vram_gib"]),
               CUBLAS_WORKSPACE_CONFIG=":4096:8")
    if ctx.get("output"):
        env["NANOCHAT_BASE_DIR"] = str(Path(ctx["output"]) / "local-cache")
    for key in ("PYTHONOPTIMIZE", "PYTEST_ADDOPTS", "NANOCHAT_TEST_BASE_FAULT",
                "NANOCHAT_TEST_BPB", "NANOCHAT_TRIAL_VOCAB"):
        env.pop(key, None)
    if ctx["device"] == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def terminate(process):
    for sig, grace in ((signal.SIGTERM, 45), (signal.SIGKILL, 5)):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            break
        try:
            process.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            continue
    process.wait()


def supervise(ctx, directory):
    try:
        import psutil
    except ImportError:
        psutil = None
    started = time.monotonic()
    deadline = started + ctx["timeout"]
    peak = 0
    save(directory / "request.json", ctx)
    with (directory / "worker.log").open("xb") as log:
        worker = subprocess.Popen([sys.executable, "-m", "scripts.validation.worker", str(directory)],
                                  start_new_session=True, env=environment(ctx), cwd=ROOT,
                                  stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        try:
            root = psutil.Process(worker.pid) if psutil else None
            while worker.poll() is None:
                if root:
                    try:
                        processes = [root, *root.children(recursive=True)]
                        peak = max(peak, sum(p.memory_info().rss for p in processes))
                    except psutil.Error:
                        pass  # A sampled child can disappear between list and stat.
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Module exceeded {ctx['timeout']} seconds")
                time.sleep(0.2)
        finally:
            if worker.poll() is None:
                terminate(worker)
    if worker.returncode:
        raise RuntimeError(f"Worker exit {worker.returncode}, see worker.log")
    result = read(directory / "result.json")
    if result.get("status") not in STATUSES or not isinstance(result.get("metrics"), dict):
        raise ValueError("Missing worker status or metrics")
    return dict(status=result["status"], metrics=result["metrics"], reason=result.get("reason"),
                peak_cuda_bytes=result.get("peak_cuda_bytes"), max_rss_bytes=peak or None,
                cpu_seconds=result.get("cpu_seconds"),
                pending_integration=result.get("pending_integration"),
                result_sha256=sha256(directory / "result.json"))


def row(module, seed):
    return dict(module=module, seed=seed, status="NOT VERIFIED", metrics={})


def previous(directory, plan, expected):
    report = load_report(directory / "report.json")
    if report["identity"] != expected or plan != report["plan"]:
        raise ValueError("Source, protocol, environment or inputs changed. Use a new --output")
    if not report.get("resumable"):
        raise ValueError("Summary or changed inputs cannot be resumed")
    for result in report["results"]:
        if result["status"] != "PASS":
            continue
        path = directory / result["attempt"] / "result.json"
        if not path.resolve().is_relative_to(directory.resolve()) or sha256(path) != result["result_sha256"]:
            raise ValueError("Missing or modified prior evidence")
        if read(path)["status"] != "PASS":
            raise ValueError("Prior evidence contradicts report")
    return report["results"]


def aggregate(paths, output):
    results, sources = [], []
    for i, path in enumerate(paths):
        data = load_report(path)
        sources.append(dict(path=str(path), source=data["source"], sha256=sha256(path)))
        results.extend({**r, "module": f"{i + 1}.{r['module']}",
                        "attempt": str(path.parent / r["attempt"]) if r.get("attempt") else None}
                       for r in data["results"])
    report = dict(schema=SCHEMA, results=results, source="multiple", protocol=digest(sources),
                  inputs=sources, resumable=False, plan=[f"{r['seed']}/{r['module']}" for r in results])
    publish(output, report)
    return overall(results)


def run(args):
    directory = args.output or ROOT / "outputs/validation" / uuid4().hex
    if args.resume:
        if not (directory / "report.json").is_file():
            raise ValueError("No validation journal at --output")
    else:
        directory.mkdir(parents=True, exist_ok=False)
    print(f"Validation: {directory}", flush=True)
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.summary:
            return 0 if aggregate(args.reports, directory) == "PASS" else 1
        return schedule(args, directory)


def schedule(args, directory):
    baseline = load_report(args.compare) if args.compare else None
    options = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k not in CONTROL}
    options["reports"] = list(map(str, args.reports))
    rows = [row(m, s) for s in args.seeds for m in args.modules]
    plan = [f"{r['seed']}/{r['module']}" for r in rows]
    source = source_id()
    snapshot = inputs(options)
    runtime = {"python": platform.python_version(), "executable": sys.executable,
               "packages": {d.name: d.version for d in importlib.metadata.distributions() if d.name},
               "visible_devices": os.getenv("CUDA_VISIBLE_DEVICES")}
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                           stderr=subprocess.DEVNULL, timeout=10).strip()
    except (OSError, subprocess.SubprocessError):
        revision = None
    protocol = digest([options, snapshot, runtime])
    identity = digest([source, protocol])
    if args.resume:
        rows = previous(directory, plan, identity)
    report = dict(schema=SCHEMA, source=source, revision=revision, identity=identity, protocol=protocol,
                  options=options, input_sha256=snapshot, runtime=runtime, resumable=True,
                  results=rows, plan=plan)
    publish(directory, report, baseline)

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    for record in rows:
        if record["status"] == "PASS":
            continue
        module, seed = record["module"], record["seed"]
        attempt = directory / f"{module}-{seed}-{uuid4().hex}"
        attempt.mkdir()
        print(f"Running {module} seed={seed}", flush=True)
        ctx = dict(options, seed=seed, module=module, output=str(attempt), source=source,
                   continue_on_error=args.continue_on_error)
        started = time.monotonic()
        interrupted = False
        record.clear()
        record.update(row(module, seed), attempt=attempt.name)
        try:
            record.update(supervise(ctx, attempt))
        except KeyboardInterrupt:
            interrupted = True
            record.update(status="BLOCKED", reason="Interrupted")
        except (OSError, RuntimeError, ValueError, KeyError) as error:
            record.update(status="FAIL", reason=str(error))
        record["seconds"] = round(time.monotonic() - started, 4)
        if source_id() != source:
            report["resumable"] = False
            record.update(status="BLOCKED", reason="Source changed during verification")
        publish(directory, report, baseline)
        print(f"{module} ({seed}): {record['status']}", flush=True)
        if interrupted or not report["resumable"] or (not args.continue_on_error
                and record["status"] in {"FAIL", "BLOCKED"}):
            break
    if snapshot != inputs(options):
        report["resumable"] = False
        for record in rows:
            if record["status"] == "PASS":
                record.update(status="BLOCKED", reason="Input bytes changed during verification")
        publish(directory, report, baseline)
    return 0 if report["status"] == "PASS" and report["resumable"] else 1
