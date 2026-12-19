"""Run matched fixed-suite trials. One process, one pinned checkpoint."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path

from eval import fixed_eval


def contrast(left, right):
    a = {i["id"]: i for i in left["items"]}
    b = {i["id"]: i for i in right["items"]}
    if a.keys() != b.keys() or not a:
        raise ValueError("Different or empty case sets")
    improved = [k for k in a if b[k]["correct"] and not a[k]["correct"]]
    regressed = [k for k in a if a[k]["correct"] and not b[k]["correct"]]
    failed = set()
    after_error = []
    for item in sorted(b.values(), key=lambda row: row.get("turn_index") or 0):
        episode = item.get("episode_id")
        if episode is None:
            continue
        if episode in failed:
            after_error.append(item["id"])
        if not item["correct"]:
            failed.add(episode)
    return {
        "accuracy_delta": (len(improved) - len(regressed)) / len(a),
        "improved": improved, "regressed": regressed,
        "right_side_turns_after_prior_error": len(after_error),
        "right_side_error_rate_after_prior_error": (
            sum(not b[k]["correct"] for k in after_error) / len(after_error) if after_error else None),
        "changed_prompts": [k for k in a if a[k]["prompt_token_sha256"] != b[k]["prompt_token_sha256"]],
    }


def summarize(report):
    rows = report["items"]
    stats = Counter()
    statuses = Counter()
    for item in rows:
        g = item["generation"]
        stats["correct"] += int(item["correct"])
        stats["items_with_calls"] += int(g["tool_call_count"] > 0)
        for key in ("tool_call_count", "tool_success_count", "sampled_tokens", "tool_tokens"):
            stats[key] += g[key]
        statuses.update(e["status"] for e in g["tool_events"])
    calls = stats["tool_call_count"]
    return {**stats, "total": len(rows), "accuracy": stats["correct"] / len(rows),
            "call_rate": stats["items_with_calls"] / len(rows),
            "call_success_rate": stats["tool_success_count"] / calls if calls else None,
            "tool_statuses": dict(statuses), "protocol_sha256": report["protocol"]["protocol_sha256"]}


def main(argv=None):
    import sys
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["capabilities"]:
        from eval.capabilities import main as run_matrix
        return run_matrix(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--history", choices=["both", "self", "gold"], default="both")
    parser.add_argument("--tools", choices=["both", "off", "calculator"], default="both")
    parser.add_argument("--step", type=int, required=True)
    args, rest = parser.parse_known_args(argv)
    if int(os.getenv("WORLD_SIZE", "1")) != 1:
        parser.error("Use a single process for paired runs")
    if any(opt.split("=")[0] in ("--output", "--overwrite", "--compare-with", "--pure-llm-mode")
           for opt in rest):
        parser.error("Output and tool policy are managed by eval_matrix")
    histories = ["gold", "self"] if args.history == "both" else [args.history]
    tools = ["off", "calculator"] if args.tools == "both" else [args.tools]
    args.output_dir.mkdir(parents=True, exist_ok=False)
    reports = {}
    summary = {"runs": {}, "contrasts": {}}
    identity = None
    for history in histories:
        for tool in tools:
            key = f"{history}_{tool}"
            output = args.output_dir / f"{key}.json"
            fixed_eval.main([*rest, "--step", str(args.step), "--history", history,
                             "--tools", tool, "--output", str(output)])
            report = json.loads(output.read_text(encoding="utf-8"))
            protocol = report["protocol"]
            current = tuple(protocol[k] for k in ("checkpoint_id", "suite_sha256", "tokenizer_sha256"))
            if identity is not None and identity != current:
                raise ValueError("Checkpoint, suite or tokenizer changed during comparison")
            identity = current
            if protocol["settings"]["generation"]["tools"] != tool:
                raise ValueError("Generation configuration overrides the requested tools")
            stats = summarize(report)
            if tool == "off" and (stats["tool_tokens"] or stats["tool_call_count"]):
                raise ValueError("Unexpected tool activity in model-only run")
            summary["runs"][key] = stats
            reports[key] = report
            if tool == "calculator" and len(tools) == 2:
                summary["contrasts"][f"calculator_minus_off_{history}"] = contrast(
                    reports[f"{history}_off"], report)
            if history == "self" and len(histories) == 2:
                summary["contrasts"][f"self_minus_gold_{tool}"] = contrast(
                    reports[f"gold_{tool}"], report)
    summary["checkpoint_id"], summary["suite_sha256"], summary["tokenizer_sha256"] = identity
    with (args.output_dir / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
