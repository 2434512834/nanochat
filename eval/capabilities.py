"""Run pinned checkpoint benchmarks or consume versioned external harness reports."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from .fixed_scoring import load_suite, sha256_file
from .promotion import evaluate_dev

CATALOG = {
    "language": ("bpb", "validation_loss"),
    "chinese": ("ceval", "cmmlu"),
    "knowledge": ("mmlu_pro",),
    "math": ("gsm8k", "math", "aime"),
    "science": ("gpqa_diamond",),
    "logic": ("bbh",),
    "coding": ("humaneval", "mbpp", "livecodebench"),
    "software": ("swe_bench_verified",),
    "instructions": ("ifeval",),
    "long_context": ("longbench", "ruler"),
    "tools": ("bfcl",),
    "dialogue": ("zh_multiturn",),
    "factuality": ("fact_qa", "unanswerable"),
    "agent": ("agent", "terminal_bench"),
}
LOWER = CATALOG["language"]


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def number(value, high=1):
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= high:
        raise ValueError(f"Invalid metric or threshold {value!r}")
    return value


def documents(path):
    with Path(path).open(encoding="utf8") as stream:
        for line in stream:
            if line.strip():
                text = json.loads(line)["text"]
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("Language validation requires nonempty text")
                yield text


def validate(matrix):
    if not isinstance(matrix, dict) or not matrix:
        raise ValueError("capabilities must contain at least one benchmark")
    cases = []
    suites, corpora = {}, {}
    for name, cfg in matrix.items():
        if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
            raise ValueError(f"Invalid benchmark name {name}")
        kind = cfg["type"]
        ceiling = math.inf if name in LOWER else 1
        number(cfg["max_regression"], ceiling)
        number(cfg["ceiling"] if name in LOWER else cfg["floor"], ceiling)
        if type(cfg["min_samples"]) is not int or cfg["min_samples"] < 1:
            raise ValueError("min_samples must be positive")
        if not re.fullmatch("[a-f0-9]{64}", cfg["sha256"]):
            raise ValueError("Pin dataset SHA-256")
        if kind == "external":
            if not cfg["protocol"] or not cfg["reports"]:
                raise ValueError("External reports require a protocol and report directory")
        elif kind == "context" and name not in LOWER:
            if sha256_file(Path(__file__).with_name("context_curriculum.py")) != cfg["sha256"]:
                raise ValueError("Context probe implementation changed")
            if any(type(cfg[k]) is not int or cfg[k] < 1 for k in ("length", "repeats", "budget")):
                raise ValueError("Invalid context probe settings")
        elif kind == "language" and name in LOWER:
            if sha256_file(cfg["corpus"]) != cfg["sha256"]:
                raise ValueError("Language corpus changed")
            if type(cfg["window"]) is not int or cfg["window"] < 1:
                raise ValueError("Invalid scoring window")
            if cfg["corpus"] not in corpora:
                texts = list(documents(cfg["corpus"]))
                corpora[cfg["corpus"]] = len(texts)
                cases.extend({"messages": [{"role": "user", "content": text}]} for text in texts)
            if corpora[cfg["corpus"]] < cfg["min_samples"]:
                raise ValueError(f"Insufficient documents for {name}")
        elif kind == "fixed" and name not in LOWER:
            key = cfg["suite"], cfg["sha256"]
            if key not in suites:
                suites[key], _ = load_suite(cfg["suite"], expected_sha256=cfg["sha256"])
                cases.extend(suites[key])
            data = suites[key]
            if cfg.get("domain") and not any(c["domain"] == cfg["domain"] for c in data):
                raise ValueError(f"No items for {name}")
            if cfg.get("episodes") and (cfg.get("domain") or not any("episode_id" in c for c in data)):
                raise ValueError("Episode scoring requires at least one episode and no domain filter")
            count = (
                len({c["episode_id"] for c in data if "episode_id" in c})
                if cfg.get("episodes")
                else sum(not cfg.get("domain") or c["domain"] == cfg["domain"] for c in data)
            )
            if count < cfg["min_samples"]:
                raise ValueError(f"Insufficient cases for {name}")
        else:
            raise ValueError(f"Unsupported benchmark source: {name}/{kind}")
    return cases


def language(directory, step, uid, cfg):
    import torch

    from nanochat.checkpoint_manager import build_model

    device = torch.device(cfg.get("device", "cpu"))
    model, tok, meta = build_model(directory, step, device, "eval")
    window = cfg["window"]
    if meta["checkpoint_id"] != uid or window > model.config.sequence_len:
        raise ValueError("Wrong checkpoint or insufficient context for the pinned window")
    nats = tokens = byte_count = count = 0
    with torch.inference_mode():
        for text in documents(cfg["corpus"]):
            ids = [tok.get_bos_token_id(), *tok.encode(text)]
            if len(ids) == 1:
                raise ValueError("Empty token sequence")
            count += 1
            tokens += len(ids) - 1
            byte_count += len(text.encode("utf8"))
            for start in range(0, len(ids) - 1, window):
                seq = torch.tensor([ids[start : start + window + 1]], device=device)
                nats += model(seq[:, :-1].contiguous(), seq[:, 1:].contiguous(), loss_reduction="sum").item()
    if not count or sha256_file(cfg["corpus"]) != cfg["sha256"]:
        raise ValueError("Empty or changed language validation data")
    return dict(
        bpb=nats / (math.log(2) * byte_count),
        validation_loss=nats / tokens,
        total=count,
        tokens=tokens,
        bytes=byte_count,
    )


def context(directory, step, uid, cfg, detail):
    import torch

    from nanochat.checkpoint_manager import build_model
    from nanochat.engine import Engine

    from .context_curriculum import measure

    model, tok, meta = build_model(directory, step, torch.device(cfg.get("device", "cpu")), "eval")
    if meta["checkpoint_id"] != uid or cfg["length"] > model.config.sequence_len:
        raise ValueError("Wrong model or context length")
    result = measure(Engine(model, tok), tok, cfg["length"], cfg)
    detail.write_text(json.dumps(result, ensure_ascii=False), encoding="utf8")
    return min(result["scores"].values()), cfg["repeats"], detail.name


def external(name, cfg, uid):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", uid):
        raise ValueError("Invalid checkpoint ID for report path")
    path = Path(cfg["reports"]) / name / (uid + ".json")
    raw = path.read_bytes()
    report = json.loads(raw)
    required = dict(checkpoint_id=uid, benchmark=name, protocol=cfg["protocol"], dataset_sha256=cfg["sha256"])
    if any(report.get(k) != v for k, v in required.items()):
        raise ValueError(f"Incorrect checkpoint or benchmark protocol for {path}")
    return report["score"], report["total"], hashlib.sha256(raw).hexdigest()


def decide(matrix, readings, previous=None):
    if set(readings) != set(matrix) or (previous is not None and set(previous["results"]) != set(matrix)):
        raise ValueError("Incomplete capability matrix")
    results, failures = {}, []
    for name, cfg in matrix.items():
        row = readings[name]
        lower = name in LOWER
        score = number(row["score"], math.inf if lower else 1)
        if type(row["total"]) is not int or row["total"] < cfg["min_samples"]:
            raise ValueError(f"Insufficient cases for {name}")
        if cfg.get("confidence_z") is not None:
            if lower or cfg["type"] != "fixed":
                raise ValueError("Wilson bounds require fixed accuracy tasks")
            z = number(cfg["confidence_z"], 10)
            n = row["total"]
            lower_bound = (score + z*z/(2*n) - z*math.sqrt(
                score*(1-score)/n + z*z/(4*n*n))) / (1+z*z/n)
            row = dict(row, lower_bound=max(0., lower_bound))
        old = previous["results"][name] if previous is not None else None
        if old and (old["total"] != row["total"] or old["protocol"] != row["protocol"]):
            raise ValueError(f"Non-comparable {name} results")
        anchor = number(old["best"], math.inf if lower else 1) if old else score
        regression = (score - anchor) if lower else (anchor - score)
        absolute = score <= cfg["ceiling"] if lower else row.get("lower_bound", score) >= cfg["floor"]
        passed = absolute and regression <= cfg["max_regression"] + 1e-12
        if not passed:
            failures.append(name)
        results[name] = dict(
            **row,
            passed=passed,
            best=(min if lower else max)(score, anchor),
            delta=score - old["score"] if old else None,
            regression=regression,
            previous_best=anchor,
            max_regression=cfg["max_regression"],
            limit=cfg["ceiling"] if lower else cfg["floor"],
        )
    # Equal-weight reporting only. No aggregate can override a failed gate.
    normalized = {name: 1 / (1 + row["score"]) if name in LOWER else row["score"]
                  for name, row in results.items()}
    return dict(results=results, failures=failures, passed=not failures,
                composite=sum(normalized.values()) / len(normalized),
                weakest=min(normalized, key=normalized.get))


def evaluate(matrix, directory, step, uid, output, previous=None):
    readings, cache = {}, {}
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    for name, cfg in matrix.items():
        kind = cfg["type"]
        protocol = digest(
            {k: v for k, v in cfg.items() if k not in ("floor", "ceiling", "min_samples", "max_regression")}
        )
        if kind == "external":
            value, total, evidence = external(name, cfg, uid)
        elif kind == "context":
            value, total, evidence = context(
                directory, step, uid, cfg, output.with_name(output.stem + "-" + name + ".json")
            )
        elif kind == "language":
            key = (kind, cfg["sha256"], cfg["window"], cfg.get("device"))
            if key not in cache:
                cache[key] = language(directory, step, uid, cfg)
            data = cache[key]
            value, total, evidence = data[name], data["total"], data
        else:
            key = (kind, cfg["sha256"], cfg.get("max_new_tokens", 64), cfg.get("device"))
            if key not in cache:
                with TemporaryDirectory(dir=output.parent) as temp:
                    report = evaluate_dev(cfg, directory, step, uid, Path(temp))
                    detail = output.with_name(output.stem + "-" + name + ".json")
                    detail.write_bytes(report.read_bytes())
                    full = json.loads(detail.read_bytes())
                    cache[key] = (full["scoring"]["normalized"], full.get("episodes"), detail.name)
            data, episodes, evidence = cache[key]
            stats = (
                episodes
                if cfg.get("episodes")
                else (data["by_domain"][cfg["domain"]] if cfg.get("domain") else data["overall"])
            )
            value, total = stats["accuracy"], stats["total"]
        readings[name] = dict(score=value, total=total, source=kind, protocol=protocol, evidence=evidence)
    result = dict(
        checkpoint_id=uid,
        step=step,
        parent_id=previous["checkpoint_id"] if previous else None,
        **decide(matrix, readings, previous),
    )
    tmp = output.with_suffix(".pending")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(output)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate local suite files and thresholds without running a model",
    )
    parser.add_argument("--config", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--step", type=int)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.list:
        print(json.dumps(CATALOG, indent=2))
        return
    if not args.config:
        parser.error("Expected --config")
    matrix = json.loads(args.config.read_bytes())["capabilities"]
    validate(matrix)
    if args.check:
        print(f"Validated {len(matrix)} metrics")
        return
    if not args.checkpoint_dir or args.step is None or not args.output:
        parser.error("Expected checkpoint-dir, step and output")
    if args.output.exists():
        parser.error("Use a fresh output report path")
    from nanochat.checkpoint_manager import _verify_candidate_checkpoint

    uid = _verify_candidate_checkpoint(args.checkpoint_dir, args.step, purpose="model")["checkpoint_id"]
    old = json.loads(args.baseline.read_bytes()) if args.baseline else None
    if old and not old["passed"]:
        parser.error("Baseline did not pass")
    result = evaluate(matrix, args.checkpoint_dir, args.step, uid, args.output, old)
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
