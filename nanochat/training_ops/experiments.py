"""Durable local attempt records. The SQLite catalog is a disposable projection."""
from contextlib import contextmanager, closing
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import sqlite3
import subprocess
import time
from uuid import uuid4

from filelock import FileLock

from nanochat.local_recipe import digest
from nanochat.run_identity import _write_json_atomic, _git_revision, git_context, source_fingerprint
from nanochat.training_routes.admission import parse_training_row


def _read(path):
    return parse_training_row(path.read_bytes())


def _now():
    return datetime.now(timezone.utc).isoformat()


def resume_command(args):
    flags = [a for a in args if a not in ("--run", "--resume")]
    if "--prepare" in flags:
        pos = flags.index("--prepare")
        del flags[pos:pos+4]
    return shlex.join(["python", "-m", "scripts.launch_text", *flags, "--run", "--resume"])


def _latest(root):
    path = root / "promoted.json"
    return _read(path) if path.is_file() else {}


@contextmanager
def experiment(root, spec, admission, args):
    """Called under the existing cycle lock after the immutable plan is published."""
    ops = spec["training_ops"]
    options = ops.get("experiment", {})
    folder = root / "attempts"
    folder.mkdir(exist_ok=True)
    last = root / "training_status.json"
    previous = _read(last) if last.exists() else {}
    attempt = uuid4().hex
    run_id = previous.get("run_id") or os.environ.get("NANOCHAT_RUN_ID") or uuid4().hex
    path = folder / (attempt + ".json")
    policy = ops.get("recovery", {})
    failures = previous.get("failures", 0) + int(previous.get("status") == "running")
    if previous.get("status") == "running":
        interrupted = dict(previous, status="interrupted", error_summary="Previous attempt exited without a terminal record")
        if previous["attempt_id"] not in {p.stem for p in folder.glob("*.json")}:
            raise ValueError("Missing previous attempt record")
        _write_json_atomic(folder / (previous["attempt_id"] + ".json"), interrupted)
    limit = policy.get("max_retries", 3)
    if type(limit) is not int or limit < 0 or failures > limit:
        raise ValueError("Retry limit reached. Inspect the error and the last healthy checkpoint.")
    repo = Path(__file__).resolve().parents[2]
    commit = _git_revision(repo)
    config = dict(stages=spec["stages"], mid_training=spec.get("mid_training"))
    if "formal_window" in spec:
        config["formal_window"] = spec["formal_window"]
    data = dict(view=(spec.get("parquet_view") or {}).get("inventory_digest"), sources=digest(spec["training_inputs"]))
    resources = admission.get("resources", [])
    start = time.monotonic()
    record = dict(version=1, run_id=run_id, attempt_id=attempt, experiment_id=options.get("id", run_id),
                  parent_run_id=options.get("parent_run_id"), stage="cycle", start_time=_now(),
                  status="running", failures=failures, resume_command=resume_command(args),
                  git_commit=commit, **git_context(repo), source_fingerprint=source_fingerprint(repo)["sha256"],
                  configuration=config, hyperparameters=ops, dataset_version=data, fixture=options.get("fixture", False),
                  tokenizer_version=ops["tokenizer"]["sha256"], random_seed=integer_seed(spec),
                  hardware=resources[0]["hardware"] if resources else {}, budget=ops.get("training_budget"),
                  environment={name: os.environ.get(name) for name in
                               ("NANOCHAT_OFFLINE", "HF_HUB_OFFLINE", "WANDB_MODE")},
                  protocol=digest(spec["evaluations"]), metrics={}, artifacts=[str(root / "plan.json")])
    if "formal_window" in spec:
        flags = [a for a in args if a not in ("--run", "--resume")]
        record["resume_command"] = shlex.join(["python", "-m", "scripts.formal_stages", *flags, "--run", "--resume"])
    env = {"NANOCHAT_RUN_ID": run_id, "NANOCHAT_OPS_COMMIT": commit or ""}
    prior = {key: os.environ.get(key) for key in env}
    _write_json_atomic(root / "preflight.json", admission)
    _write_json_atomic(path, record)
    _write_json_atomic(last, record)
    try:
        os.environ.update(env)
        yield
        record.update(status="complete", failures=0)
    except BaseException as exc:
        interrupted = isinstance(exc, KeyboardInterrupt) or (
            isinstance(exc, (subprocess.CalledProcessError, SystemExit))
            and getattr(exc, "returncode", getattr(exc, "code", None)) in (-15, -2, 130, 143))
        record.update(status="paused" if interrupted else "failed", failures=failures + int(not interrupted),
                      error_summary=f"{type(exc).__name__}: {str(exc)[:2048]}")
        raise
    finally:
        for name, value in prior.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        record.update(end_time=_now(), duration=time.monotonic()-start)
        try:
            latest = _latest(root)
            record.update(checkpoint_id=latest.get("checkpoint_id"), model_id=latest.get("checkpoint_id"),
                          last_promoted=latest, recoverable="REQUIRES_PREFLIGHT")
            if latest:
                record["metrics"]["last_promoted_mean"] = latest["mean"]
            ledger = root / "training_budget.json"
            if ledger.exists():
                from nanochat.training_ops.resource_budget import read_budget
                state = read_budget(ledger)["state"]
                record.update(budget_spent=state["used"])
                record["metrics"]["gpu_hours"] = state["gpu_seconds"]/3600
        except (KeyError, ValueError, OSError) as exc:
            record.update(recoverable="BLOCKED", recovery_error=str(exc))
        _write_json_atomic(path, record)
        _write_json_atomic(last, record)


def integer_seed(spec):
    from nanochat.training_routes.budgets import integer
    if "formal_window" in spec:
        base = next((stage for stage in spec["stages"] if stage["mode"] == "base"), None)
        return integer(base or spec["formal_window"]["base_template"], "model-seed", 42)
    return integer(spec["stages"][1], "model-seed", 42)


def finish_reports(root, config):
    if config.get("report", {}).get("enabled", False):
        from nanochat.training_ops.report import build_report
        out = root / "reports" / _read(root / "training_status.json")["attempt_id"]
        out.parent.mkdir(exist_ok=True)
        build_report(root, out)
    index = config.get("experiment", {}).get("index")
    if index:
        catalog(index, root)


def _attempt(manifest):
    info = _read(manifest)
    folder = manifest.parent
    config = info["effective_config"]
    metrics = {}
    status = "incomplete"
    end = duration = None
    updates = targets = inputs = 0
    rates = failure = None
    seconds = 0.
    timed = 0
    with (folder / "events.jsonl").open("rb") as stream:
        for sequence, line in enumerate(stream):
            if not line.endswith(b"\n"):
                status = "incomplete"
                break
            event = parse_training_row(line)
            if (event["sequence"] != sequence or event["run_id"] != info["run_id"]
                    or event["attempt_id"] != info["attempt_id"] or event["phase"] != info["phase"]):
                raise ValueError(f"Event identity or sequence mismatch: {folder}")
            if event["event"] == "update":
                updates += 1
                rates = event.get("learning_rates", rates)
                dt = event.get("step_seconds")
                if type(dt) in (float, int) and dt > 0:
                    seconds += dt
                    timed += 1
                targets += event.get("valid_targets", 0)
                inputs += event.get("nominal_tokens", 0)
                metrics.update({name: event[name] for name in (
                    "loss_per_target", "window_ce", "perplexity", "valid_targets_per_second",
                    "step_seconds", "allocated", "reserved") if name in event})
            elif event["event"] in {"health", "health_validation", "steady_training"}:
                metrics.update({name: x for name, x in event.get("metrics", {}).items()
                                if type(x) in (int, float)})
            elif event["event"] in ("error", "failed", "exception", "oom"):
                failure = event.get("reason") or event.get("error") or event["event"]
            elif event["event"] == "finished":
                status = event["status"]
                end = event["at_utc"]
                duration = event.get("attempt_wall_seconds")
                metrics.update({k: v for k, v in event.items() if type(v) in (int, float)
                                and k not in {"sequence", "schema_version"}})
    binding = info.get("source_checkpoint") or {}
    if timed == updates and seconds > 0:
        metrics.update(input_tokens_per_second=inputs/seconds, supervised_tokens_per_second=targets/seconds)
    return dict(run_id=info["run_id"], attempt_id=info["attempt_id"], stage=info["phase"],
                learning_rate=rates, failure_reason=failure,
                experiment_id=info["run_id"], status=status, start_time=info["started_at_utc"], end_time=end,
                fixture=bool(info.get("fixture")),
                duration=duration, configuration=config, dataset_version=info.get("data_fingerprints"),
                tokenizer_version=info.get("tokenizer_sha256"), source_checkpoint=binding,
                hardware=info.get("topology"), random_seed=config.get("model_seed", config.get("sft_shuffle_seed")),
                metrics=dict(metrics, updates=updates), input_tokens=inputs, supervised_tokens=targets,
                artifacts=[str(manifest), str(folder / "events.jsonl")],
                **{k: info.get(k) for k in ("branch", "dirty_state", "git_commit", "source_fingerprint",
                                             "environment", "working_tree_changes")})


def records(root):
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Expected a local experiment directory")
    fixture = False
    for path in sorted((root / "attempts").glob("*.json")):
        row = _read(path)
        fixture |= bool(row.get("fixture"))
        yield row
    from nanochat.checkpoint_manager import CHECKPOINT_FAMILIES
    indexed = {}
    dirs = {root}
    for family in set(CHECKPOINT_FAMILIES.values()):
        dirs.update(p for p in (root / family).glob("*") if p.is_dir() and not p.is_symlink())
    for directory in sorted(dirs):
        for path in sorted(directory.glob("meta_*.json")):
            if not path.stem[5:].isdigit():
                continue
            meta = _read(path)
            identity = meta.get("run_identity") or {}
            if identity.get("attempt_id"):
                indexed[identity["attempt_id"]] = meta
            stage = meta.get("stage_training", {})
            source = stage.get("source") or {}
            checkpoint = meta["checkpoint_id"]
            yield dict(run_id=meta.get("run_id") or identity.get("run_id") or checkpoint,
                       stage=meta.get("stage_id") or directory.parent.name, attempt_id="model-" + checkpoint,
                       status="recorded", checkpoint_id=checkpoint, model_id=checkpoint,
                       parent_checkpoint_id=meta.get("parent_checkpoint_id") or meta.get("source_checkpoint_id")
                       or meta.get("indexer_parent") or source.get("checkpoint_id"),
                       step=meta["step"], configuration=meta["model_config"], dataset_version=meta.get("dataset_hash"),
                       tokenizer_version=meta.get("tokenizer", {}).get("sha256"), metrics=stage.get("after") or {},
                       artifacts=[str(path)], fixture=fixture or bool(meta.get("fixture")), integrity="NOT VERIFIED")
        for path in sorted(directory.glob("run_records/*/*/manifest.json")):
            row = _attempt(path)
            meta = indexed.get(row["attempt_id"], {})
            row.update(fixture=fixture or row["fixture"] or bool(meta.get("fixture")), checkpoint_id=meta.get("checkpoint_id"),
                       model_config=meta.get("model_config") or row["configuration"].get("model_config"),
                       sampling=meta.get("sft_resume", {}).get("config", {}).get("sampling_recipe_sha256")
                       or meta.get("user_config", {}).get("shuffle_seed"),
                       budget=meta.get("training_schedule") or meta.get("budget_state", {}).get("state", {}).get("config"),
                       protocol=meta.get("sft_eval_protocol", meta.get("validation_protocol")),
                       hyperparameters=meta.get("user_config"), model_id=meta.get("checkpoint_id"))
            yield row
    for path in sorted((root / "development_metrics").glob("evaluation-*.json")):
        from nanochat.training_ops.evaluation import read_evaluation
        if path.is_symlink() or path.parent.is_symlink():
            raise ValueError("Unexpected link for development metrics")
        row = read_evaluation(path, _read(path))
        yield dict(row, fixture=fixture or row["fixture"], artifacts=[str(path)])
    for path in sorted(root.glob("decision-*.json")):
        decision = _read(path)
        candidate = decision.get("candidate")
        if not candidate:
            continue
        key = candidate["checkpoint_id"]
        yield dict(run_id=(_read(root / "training_status.json")["run_id"] if (root / "training_status.json").exists() else key),
                   attempt_id="decision-" + key, status="promoted" if decision["passed"] else "rejected",
                   stage=candidate.get("name", candidate["mode"]), model_id=key, checkpoint_id=key,
                   parent_checkpoint_id=(decision.get("parent") or {}).get("checkpoint_id"),
                   metrics={"accuracy": candidate["mean"]}, artifacts=[str(path)], fixture=fixture)


@contextmanager
def _database(index, create=False):
    path = Path(index).resolve()
    if not create and not path.exists():
        raise FileNotFoundError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path) + ".lock", timeout=30):
        with closing(sqlite3.connect(path, timeout=30)) as db:
            if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
                raise ValueError("Damaged catalog. Rebuild from manifests into a fresh file.")
            if create:
                if db.execute("PRAGMA application_id").fetchone()[0] not in (0, 0x4E434154):
                    raise ValueError("Unrelated SQLite file")
                if db.execute("PRAGMA application_id").fetchone()[0] == 0 and db.execute(
                        "SELECT 1 FROM sqlite_master LIMIT 1").fetchone():
                    raise ValueError("Choose a fresh catalog path")
                db.execute("PRAGMA application_id=0x4E434154")
                db.execute("CREATE TABLE IF NOT EXISTS attempts (root TEXT, id TEXT, payload TEXT, "
                           "PRIMARY KEY(root, id))")
                db.execute("CREATE TABLE IF NOT EXISTS archives (run_id TEXT PRIMARY KEY, archived INTEGER)")
            if db.execute("PRAGMA application_id").fetchone()[0] != 0x4E434154:
                raise ValueError("Not a nanochat experiment catalog")
            with db:
                yield db


def catalog(index, root):
    root = Path(root).resolve(strict=True)
    rows = list(records(root))
    if not rows:
        raise ValueError(f"No attempt or checkpoint manifests under {root}")
    with _database(index, create=True) as db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("DELETE FROM attempts WHERE root=?", (str(root),))
        db.executemany("INSERT INTO attempts VALUES(?,?,?)", (
            (str(root), row["attempt_id"], json.dumps(row, ensure_ascii=False, allow_nan=False)) for row in rows))
    return len(rows)


def archive(index, run_id, archived=True):
    with _database(index) as db:
        if db.execute("SELECT 1 FROM attempts WHERE json_extract(payload,'$.run_id')=? LIMIT 1", (run_id,)).fetchone() is None:
            raise ValueError("Unknown run_id")
        db.execute("INSERT OR REPLACE INTO archives VALUES (?,?)", (run_id, int(archived)))


def query(index, *, run_ids=(), stage=None, status=None, archived=False):
    with _database(index) as db:
        hidden = {key for key, in db.execute("SELECT run_id FROM archives WHERE archived=1")}
        rows = []
        for root, data in db.execute("SELECT root,payload FROM attempts ORDER BY root,id"):
            row = parse_training_row(data)
            if ((run_ids and row["run_id"] not in run_ids) or (stage and stage != row["stage"])
                    or (status and status != row["status"]) or (not archived and row["run_id"] in hidden)):
                continue
            rows.append(dict(row, root=root, archived=row["run_id"] in hidden))
    return sorted(rows, key=lambda row: row.get("start_time") or "")


def lineage(index, checkpoint_id):
    parents = {}
    for row in query(index, archived=True):
        if "parent_checkpoint_id" not in row:
            continue
        key, parent = row["checkpoint_id"], row["parent_checkpoint_id"]
        if key in parents and parent and parents[key] and parents[key] != parent:
            # A resumption checkpoint and a stage parent have different roles.
            if not row["attempt_id"].startswith("decision-"):
                parents[key] = parent
        else:
            parents[key] = parent or parents.get(key)
    chain = []
    while checkpoint_id:
        if checkpoint_id in chain:
            raise ValueError("Cycle in checkpoint lineage")
        chain.append(checkpoint_id)
        if checkpoint_id not in parents:
            return dict(chain=chain, missing=checkpoint_id)
        checkpoint_id = parents[checkpoint_id]
    return dict(chain=chain, missing=None)
