"""Run four independent fixed evaluations on one local checkpoint in WSL."""

import argparse
import json
import os
from pathlib import Path

from eval import fixed_eval


SUITE = Path(__file__).resolve().parents[1] / "eval/zh_multiturn_dev_v2.jsonl"
DIGEST = "d504439b0d7f771ed3909faf219994537fb130d940536a24998389173c5ba955"


def paired_changes(before, after, *, followups_only=False):
    """Compare the same cases, excluding independent prompts for history contrasts."""
    left = {item["id"]: item for item in before}
    right = {item["id"]: item for item in after}
    if not left or len(left) != len(before) or len(right) != len(after) or left.keys() != right.keys():
        raise ValueError("Mode reports have missing or duplicate cases")
    groups = {}
    for key, a in left.items():
        b = right[key]
        if any(a[k] != b[k] for k in ("domain", "episode_id", "turn_index", "answer")):
            raise ValueError(f"Case definition changed for {key}")
        if not a["turn_index"]:
            if a["prompt_token_sha256"] != b["prompt_token_sha256"]:
                raise ValueError(f"Initial prompt changed for {key}")
            if followups_only:
                continue
        group = groups.setdefault(a["domain"], {"total": 0, "both_correct": 0, "both_wrong": 0,
                                               "wrong_to_correct": [], "correct_to_wrong": []})
        group["total"] += 1
        if a["correct"] == b["correct"]:
            group["both_correct" if a["correct"] else "both_wrong"] += 1
        else:
            group["correct_to_wrong" if a["correct"] else "wrong_to_correct"].append(key)
    return groups


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    args = parser.parse_args(argv)
    if int(os.environ.get("WORLD_SIZE", 1)) != 1:
        parser.error("Use a single process for the four-mode runner")
    modes = [(history, tools) for history in ("gold", "self") for tools in ("off", "calculator")]
    outputs = [args.output_dir / f"{h}-{t}.json" for h, t in modes]
    comparison = args.output_dir / "comparison.json"
    if any(path.exists() for path in [*outputs, comparison]):
        parser.error("An output report already exists. Select a new output directory.")
    identity = None
    items = {}
    protocols = {}
    for (history, tools), path in zip(modes, outputs, strict=True):
        fixed_eval.main([
            "--checkpoint-dir", str(args.checkpoint_dir), "--step", str(args.step),
            "--suite", str(SUITE), "--suite-sha256", DIGEST, "--output", str(path),
            "--history", history, "--tools", tools, "--max-new-tokens", str(args.max_new_tokens),
        ])
        report = json.loads(path.read_text(encoding="utf-8"))
        protocol = report["protocol"]
        settings = protocol["settings"]
        generation = settings["generation"]
        if (generation["history"], generation["tools"]) != (history, tools):
            raise ValueError("Effective evaluation mode differs from requested mode")
        common = {k: v for k, v in settings.items() if k not in ("history_encoding", "generation")}
        common["generation"] = {k: v for k, v in generation.items() if k not in ("tools", "history")}
        current = (protocol["checkpoint_id"], protocol["tokenizer_sha256"], protocol["suite_sha256"],
                   report["model"]["checkpoint_file_sha256"], report["environment"]["source_sha256"], common)
        if identity is not None and identity != current:
            raise ValueError("Checkpoint, code, tokenizer, suite or shared settings changed between runs")
        identity = current
        items[path.stem] = report["items"]
        protocols[path.stem] = protocol["protocol_sha256"]
        print(f"{history}/{tools}  episodes={report['episodes']['accuracy']:.2%}  {path}")
    contrasts = {}
    for left, right, followups in (
        ("gold-off", "gold-calculator", False), ("self-off", "self-calculator", False),
        ("gold-off", "self-off", True), ("gold-calculator", "self-calculator", True),
    ):
        contrasts[f"{left}_to_{right}"] = {
            "followups_only": followups,
            "by_domain": paired_changes(items[left], items[right], followups_only=followups),
        }
    with comparison.open("x", encoding="utf-8") as stream:
        json.dump({"checkpoint_id": identity[0], "suite_sha256": DIGEST,
                   "protocols": protocols, "contrasts": contrasts}, stream, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
