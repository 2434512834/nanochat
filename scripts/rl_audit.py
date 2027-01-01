"""Offline RL reward calibration, trajectory review and checkpoint acceptance."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from nanochat.checkpoint_manager import _verify_candidate_checkpoint
from eval.fixed_scoring import compare_reports
from nanochat.training_routes.admission import parse_training_json
from nanochat.training.rl_validation import validate_resume_state
from nanochat.training.rng import validate_training_rng_snapshot
from eval.gsm8k import GSM8K


def calibrate(cases):
    scorer = GSM8K.__new__(GSM8K)
    counts = Counter()
    defects = []
    seen = set()
    for case in cases:
        key = case["id"]
        if not key or key in seen or case["expected"] not in (0, 1, "invalid_reference"):
            raise ValueError("Calibration requires unique IDs and binary or invalid_reference labels")
        seen.add(key)
        conversation = {"messages": [{"role": "assistant", "content": [
            {"type": "text", "text": case["reference"]}]}]}
        try:
            actual = scorer.reward(conversation, case["response"])
        except ValueError as error:
            if "reference" not in str(error):
                raise
            actual = "invalid_reference"
        if actual == case["expected"]:
            counts["matched"] += 1
        else:
            category = ("reference_error" if "invalid_reference" in (actual, case["expected"])
                        else "false_positive" if actual else "false_negative")
            counts[category] += 1
            defects.append({"id": key, "expected": case["expected"], "actual": actual, "category": category})
    if not seen:
        raise ValueError("No calibration cases")
    return {"total": len(seen), "counts": dict(counts), "defects": defects, "passed": not defects}


def verify_resume(directory, step):
    meta = _verify_candidate_checkpoint(directory, step, purpose="resume")
    state = meta["rl_resume"]
    world = state["world_size"]
    size = state["config"]["examples_per_step"]
    if world < 1 or size % world or meta["optimizer_ranks"] != list(range(world)):
        raise ValueError("Inconsistent optimizer rank coverage or batch size")
    verified = validate_resume_state(
        state, step=step, world_size=world, num_attempts=state["num_attempts"],
        examples_per_rank=size // world, data_fingerprint=state["data_fingerprint"],
        eval_data_fingerprint=state["eval_data_fingerprint"], validation_partition=state["validation_partition"])
    for rank in state["rank_states"]:
        validate_training_rng_snapshot(rank["rng"], requires_cuda=state["device_type"] == "cuda")
    # The final attempt can also be a recovery point written before an error.
    labels_path = Path(directory) / "labels.json"
    if labels_path.is_symlink():
        raise ValueError("RL checkpoint labels must not be a symbolic link")
    labels = parse_training_json(labels_path.read_bytes()) if labels_path.exists() else {"version": 1}
    if not isinstance(labels, dict) or labels.get("version") != 1:
        raise ValueError("Invalid RL checkpoint labels")
    complete = (step == state["num_attempts"] and state["successful_update_step"] > 0
                and state["no_signal_windows"] < state["config"]["max_no_signal_windows"]
                and labels.get("final") == {"step": step, "checkpoint_id": meta["checkpoint_id"]})
    return {"checkpoint_id": meta["checkpoint_id"], "run_id": state["run_id"], "step": step,
            "successful_updates": state["successful_update_step"], "world_size": world,
            "probe_sha256": state["policy_probe_sha256"], "lineage_verified": verified,
            "complete": complete}


def review(events, *, max_kl=None, max_logp_gap=None, max_update_ratio=None):
    problems = []
    reasons = Counter()
    metrics = {"fixed_policy_kl_before_after": max_kl,
               "rollout_train_logp_max_abs": max_logp_gap,
               "sampled_parameter_update_ratio": max_update_ratio}
    peaks = {}
    updates = 0
    last = None
    evaluations = []
    for entry in events:
        kind = entry["event"]
        step = entry["step"]
        if kind == "technical_failure":
            problems.append([step, entry["stage"]])
        if kind == "evaluation":
            evaluations.append({"step": step, "pass_k": entry["pass_k"]})
        if kind not in ("update", "rollout_skipped"):
            continue
        updates += kind == "update"
        if kind == "rollout_skipped":
            reasons[entry["reason"]] += 1
        successful = entry.get("successful_update_step")
        if (type(step) is not int or step < 1 or type(successful) is not int
                or not int(kind == "update") <= successful <= step - int(kind == "rollout_skipped")):
            problems.append([step, "invalid update counters"])
            continue
        if last and (step != last["step"] + 1 or entry["successful_update_step"] !=
                     last["successful_update_step"] + int(kind == "update")):
            problems.append([step, "inconsistent update counters"])
        last = entry
        counts = ("valid_targets", "sampled_tokens", "zero_reward_groups", "full_reward_groups",
                  "mixed_reward_groups", "reward_groups", "mixed_group_sampled_tokens")
        if any(type(entry.get(key)) is not int or entry[key] < 0 for key in counts):
            problems.append([step, "invalid rollout counts"])
            continue
        mixed_tokens = entry["mixed_group_sampled_tokens"]
        if (entry["reward_groups"] == 0 or mixed_tokens > entry["sampled_tokens"]
                or (entry["mixed_reward_groups"] == 0 and mixed_tokens > 0)):
            problems.append([step, "inconsistent mixed reward targets"])
        if kind == "rollout_skipped" and mixed_tokens > 0:
            problems.append([step, "skipped despite learning signal"])
        if (entry["valid_targets"] != entry["sampled_tokens"] or
                entry["zero_reward_groups"] + entry["full_reward_groups"] +
                entry["mixed_reward_groups"] != entry["reward_groups"]):
            problems.append([step, "invalid denominator"])
        if kind == "update" and (entry["valid_targets"] <= 0 or entry["mixed_group_sampled_tokens"] <= 0):
            problems.append([step, "update without signal"])
        for field, limit in metrics.items():
            if field in entry:
                value = entry[field]
                if not math.isfinite(value) or value < 0:
                    problems.append([step, "invalid " + field])
                else:
                    peaks[field] = max(peaks.get(field, 0), value)
                    if limit is not None and value > limit:
                        problems.append([step, field])
    for field, limit in metrics.items():
        if limit is not None and field not in peaks:
            problems.append([None, "missing " + field])
    if not events or events[-1].get("status") != "complete" or events[-1]["event"] != "finished":
        problems.append([None, "incomplete attempt"])
    elif last is not None and (events[-1]["step"] != last["step"] or
                               events[-1].get("successful_update_step") != last["successful_update_step"]):
        problems.append([events[-1]["step"], "inconsistent final counters"])
    if not updates:
        problems.append([None, "no successful updates in this attempt"])
    if not evaluations:
        problems.append([None, "missing dev evaluation"])
    return {"updates": updates, "skips": dict(reasons), "peaks": peaks, "evaluations": evaluations,
            "problems": problems, "passed": not problems}


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=Path(__file__).resolve().parents[1] / "eval/rl_reward_checks.jsonl")
    parser.add_argument("--events", type=Path, help="One run_records attempt events.jsonl")
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--step", type=int)
    parser.add_argument("--before", type=Path)
    parser.add_argument("--after", type=Path)
    parser.add_argument("--max-accuracy-drop", type=float, default=0.)
    parser.add_argument("--max-kl", type=float)
    parser.add_argument("--max-logp-gap", type=float)
    parser.add_argument("--max-update-ratio", type=float)
    parser.add_argument("--trajectories", nargs="+", type=Path, help="One attempt's per-rank audit files")
    parser.add_argument("--length-experiment", choices=("shaping", "filtering"))
    parser.add_argument("--shadow-penalty", type=float)
    args = parser.parse_args()
    if bool(args.before) != bool(args.after) or bool(args.checkpoint_dir) != (args.step is not None):
        parser.error("Pair --before with --after and --checkpoint-dir with --step")
    limits = [args.max_kl, args.max_logp_gap, args.max_update_ratio]
    if any(x is not None and (not math.isfinite(x) or x < 0) for x in limits) or not 0 <= args.max_accuracy_drop <= 1:
        parser.error("Invalid audit threshold")
    if not args.events and any(x is not None for x in limits):
        parser.error("Probe thresholds require --events")
    if args.length_experiment and not args.trajectories:
        parser.error("Length experiments require --trajectories")
    if (args.length_experiment == "shaping") != (args.shadow_penalty is not None):
        parser.error("Pair --length-experiment shaping with --shadow-penalty")
    report = {"calibration": calibrate(read_rows(args.cases))}
    passed = report["calibration"]["passed"]
    if args.trajectories:
        from experiments.rl_overlong import shadow_lengths

        def groups():
            for path in args.trajectories:
                with path.open(encoding="utf-8") as stream:
                    for line in stream:
                        yield json.loads(line)
        report["length_simulation"] = shadow_lengths(
            groups(), mode=args.length_experiment, penalty=args.shadow_penalty
        )
    if args.events:
        events = read_rows(args.events)
        report["attempt"] = review(events, max_kl=args.max_kl, max_logp_gap=args.max_logp_gap,
                                   max_update_ratio=args.max_update_ratio)
        passed &= report["attempt"]["passed"]
    if args.checkpoint_dir:
        saved = verify_resume(args.checkpoint_dir, args.step)
        report["resume"] = saved
        passed &= saved["lineage_verified"] and saved["complete"] and saved["successful_updates"] > 0
        if args.events:
            if (not events or any(e["run_id"] != saved["run_id"] for e in events)
                    or events[-1]["step"] != saved["step"]
                    or events[-1].get("successful_update_step") != saved["successful_updates"]
                    or any(e.get("policy_probe_sha256", saved["probe_sha256"]) != saved["probe_sha256"] for e in events)):
                raise ValueError("Run events and checkpoint disagree")
    if args.before:
        before, after = [json.loads(p.read_text(encoding="utf-8")) for p in (args.before, args.after)]
        if args.checkpoint_dir and after["protocol"]["checkpoint_id"] != saved["checkpoint_id"]:
            raise ValueError("After report does not evaluate this checkpoint")
        report["capability"] = compare_reports(before, after, max_accuracy_drop=args.max_accuracy_drop)
        passed &= report["capability"]["observed_threshold_passed"]
    report["requested_checks_passed"] = passed
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
