"""Run a foreground evaluation matrix. Reports never pool modes, histories or seeds."""
import argparse
import hashlib
import re
from pathlib import Path

from nanochat.training_routes.admission import parse_training_row
from scripts import zh_eval

_LIMITS = ("max_new_tokens", "max_tool_calls", "candidates", "refinements")


def _distinct(values, predicate):
    return (isinstance(values, list) and bool(values) and all(map(predicate, values))
            and len(set(values)) == len(values))


def plan(args, config):
    if (set(config) != {"version", "splits", "seeds", "jobs", *_LIMITS}
            or type(config["version"]) is not int or config["version"] != 1
            or not _distinct(config["splits"], lambda s: s in ("dev", "test", "ood"))
            or not _distinct(config["seeds"], lambda n: type(n) is int and 0 <= n < 2**63)
            or not isinstance(config["jobs"], list) or not config["jobs"]
            or any(type(config[k]) is not int for k in _LIMITS)):
        raise ValueError("Invalid evaluation matrix v1")
    common = ["--checkpoint-dir", str(args.checkpoint_dir), "--step", str(args.step),
              "--device-type", args.device_type]
    if args.attention_backend:
        common += ["--attention-backend", args.attention_backend]
    for key in _LIMITS:
        common += ["--" + key.replace("_", "-"), str(config[key])]
    specs = []
    for job in config["jobs"]:
        if (not isinstance(job, dict) or set(job) - {"mode", "history", "tasks"}
                or job.get("mode") not in ("free", "constrained", "rerank", "verified", "tool")
                or job.get("history") not in ("self", "gold")
                or ("tasks" in job and not _distinct(job["tasks"], lambda t:
                    isinstance(t, str) and re.fullmatch(r"(?:specialist\.)?[a-z_]+|D(?:0[1-9]|1[0-9]|2[0-3])", t)))):
            raise ValueError("Invalid mode, history or task selection in matrix")
        specs.append((job["mode"], job["history"], sorted(job.get("tasks", [])), "off"))
    if args.control_ablation:
        for control in ("off", "auto"):
            spec = ("free", "self", ["style"], control)
            if spec not in specs:
                specs.append(spec)
    jobs = []
    names = set()
    for split in config["splits"]:
        for mode, history, tasks, control in specs:
            # Only search samples beyond a greedy first draw.
            seeds = config["seeds"] if mode in ("rerank", "verified") else config["seeds"][:1]
            for seed in seeds:
                selection = "-".join(tasks) or "all"
                name = f"{split}.{mode}.{history}.{selection}.{control}.{seed}.json"
                if name in names:
                    raise ValueError(f"Duplicate evaluation job {name}")
                names.add(name)
                command = [*common, "--suite", str(args.data_dir/f"{split}.jsonl"),
                           "--output", str(args.output_dir/name), "--seed", str(seed),
                           "--mode", mode, "--history", history, "--control", control]
                if tasks:
                    command.extend(["--tasks", *tasks])
                if args.baseline_dir:
                    baseline = args.baseline_dir/name
                    if not baseline.is_file():
                        raise FileNotFoundError(baseline)
                    command.extend(["--compare-with", str(baseline)])
                if args.sandbox_code and mode != "tool" and (not tasks or {"code", "specialist.code"}.intersection(tasks)):
                    command.append("--sandbox-code")
                jobs.append(zh_eval.options(command))
    return jobs


def main(argv=None):
    from nanochat.flash_attention import add_attention_backend_argument
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_attention_backend_argument(p)
    p.add_argument("--config", type=Path, default=zh_eval.ROOT/"configs/training/zh_eval.json")
    p.add_argument("--checkpoint-dir", type=Path, required=True)
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--device-type", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--baseline-dir", type=Path)
    p.add_argument("--control-ablation", action="store_true")
    p.add_argument("--sandbox-code", action="store_true")
    args = p.parse_args(argv)
    if args.output_dir.exists():
        p.error("Choose a new output directory")
    raw = args.config.read_bytes()
    jobs = plan(args, parse_training_row(raw))
    manifest_path = args.data_dir/"manifest.json"
    manifest = manifest_path.read_bytes()
    digests = parse_training_row(manifest)["files"]
    reports, runtime = [], None
    for job in jobs:
        rows, suite = zh_eval.suite_for(job)
        if suite["sha256"] != digests[job.suite.name]:
            raise ValueError("Manifest changed between jobs")
        if runtime is None:
            runtime = zh_eval.load_runtime(job)
            if args.control_ablation and not getattr(runtime.model.config, "conditional_embedding", False):
                raise ValueError("Control ablation requires a conditional embedding checkpoint")
            args.output_dir.mkdir(parents=True, exist_ok=False)
        reports.append(zh_eval.run_job(job, runtime, rows, suite))
    if raw != args.config.read_bytes() or manifest != manifest_path.read_bytes():
        raise ValueError("Evaluation configuration or manifest changed")
    for path in {job.suite for job in jobs}:
        if hashlib.sha256(path.read_bytes()).hexdigest() != digests[path.name]:
            raise ValueError("Evaluation split changed between jobs")
    zh_eval.publish(args.output_dir/"matrix.json", dict(
        checkpoint_id=runtime.checkpoint, config_sha256=hashlib.sha256(raw).hexdigest(),
        manifest_sha256=hashlib.sha256(manifest).hexdigest(), reports=reports,
    ))


if __name__ == "__main__":
    main()
