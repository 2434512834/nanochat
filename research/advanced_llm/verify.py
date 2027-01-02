"""Verify archived experimental evidence without weights, network, GPU or third-party packages."""

from pathlib import Path
import hashlib
import json
import math


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "benchmarks"


def unique(pairs):
    result = dict(pairs)
    if len(pairs) != len(result):
        raise ValueError("Repeated key")
    return result


def load(path):
    def reject(value):
        raise ValueError(f"Not a JSON number {value}")

    return json.loads(path.read_bytes(), object_pairs_hook=unique, parse_constant=reject)


def check(ok, label):
    if not ok:
        raise ValueError(f"Archive inconsistent at {label}")


def verify():
    manifest = load(DATA / "manifest.json")
    models = [f"A{i}" for i in range(9)] + [f"A{i}_12k" for i in range(1, 6)]
    names = models + ["A3_replay", "A9_base", "A9_extended", "pilot_A9", "pilot_A9_base"]
    names += ["branch_base", "branch_sft"]
    names += [f"trial-{i:03}" for i in range(4)]
    check(set(names) == manifest.keys(), "experiment set")
    records = {}
    for key in names:
        paths = manifest[key]
        check(set(paths) == {key + ".result.json", key + ".predictions.json"}, key)
        for name, sha in paths.items():
            check(hashlib.sha256((DATA / name).read_bytes()).hexdigest() == sha, name)
        data = load(DATA / (key + ".result.json"))
        predictions = load(DATA / (key + ".predictions.json"))
        cfg = data["identity"]["config"]
        t = cfg["training"]
        check(data["completed"] and len(data["steps"]) == t["steps"], key)
        check(data["cache"]["cursor"] == cfg["model"]["context"], key)
        for i, step in enumerate(data["steps"], 1):
            check(step["step"] == i and step["labels"] > 0 and step["changed_tensors"] > 0, key)
            for field in ("objective", "gradient_before_clip", "update_norm", "lr", "effective_tps"):
                check(math.isfinite(step[field]) and step[field] > 0, (key, i, field))
        check(len({(row["suite"], row["id"]) for row in predictions}) == len(predictions), key)
        check(set(data["scores"]) == {r["suite"] for r in predictions}, key)
        for suite, score in data["scores"].items():
            group = [r for r in predictions if r["suite"] == suite]
            check(len(group) == score["total"] and sum(r["passed"] for r in group) == score["correct"], key)
        records[key] = data
    for group in [models[:9], models[9:]]:
        ref = records[group[0]]["identity"]
        for name in group:
            identity = records[name]["identity"]
            for k in ("sources", "environment", "source_code"):
                check(identity[k] == ref[k], (name, k))
            for k in ("training", "data", "evaluation"):
                check(identity["config"][k] == ref["config"][k], (name, k))
            check(
                load(ROOT.parents[1] / "configs" / "experiments" / "advanced_llm" / (name + ".json")) == identity["config"],
                name,
            )
        prompts = lambda k: [
            (r["suite"], r["id"], r["prompt_sha256"]) for r in load(DATA / (k + ".predictions.json"))
        ]
        check(all(prompts(k) == prompts(group[0]) for k in group), group)
    for prefix, child in [("", "A9_extended"), ("pilot_", "pilot_A9")]:
        check(
            records[child]["identity"]["parent_sha256"] == records[prefix + "A9_base"]["checkpoint"], child
        )
    check(
        records["branch_sft"]["identity"]["parent_sha256"] == records["branch_base"]["checkpoint"],
        "clean curriculum",
    )
    for filename, expected in {
        "A9_math.json": "ee7a37589c1b7f9b1bd28d9298e7c07efa596a9a81df1ad9db32ecbadbe3e14f",
        "cache_precision.json": "39e3ad6e9b43cffb90f571e152cb426f371323fe84bc093bcdac09fc05b27b0d",
    }.items():
        check(hashlib.sha256((DATA / filename).read_bytes()).hexdigest() == expected, filename)
    precision = load(DATA / "cache_precision.json")
    reference_run = load(DATA / "A9_math.json")
    check(
        precision["checkpoint"] == reference_run["checkpoint"] == records["A9_extended"]["checkpoint"],
        "backend comparison source",
    )
    check(reference_run["backend"] == "math" and reference_run["device"] == "cuda", "backend")
    auto = load(DATA / "A9_extended.predictions.json")
    alternative = reference_run["predictions"]
    check(len(auto) == len(alternative) == 109, "backend question count")
    changed = 0
    for a, b in zip(auto, alternative):
        check(all(a[k] == b[k] for k in ("suite", "id", "prompt_sha256")), "backend question")
        check(a["passed"] == b["passed"] and a["stop"] == b["stop"], "backend outcome")
        changed += a["prediction"] != b["prediction"]
    check(changed == 13, "backend response changes")
    compare = load(DATA / "qwen3_comparison.json")
    submitted = load(DATA / "qwen3_answers.json")
    prompt = load(DATA / "questions.json")
    check(compare["complete"] and compare["checkpoint"] == records["A9_extended"]["checkpoint"], "control")
    check(
        compare["protocol_sha256"] == submitted["protocol_sha256"] == prompt["protocol_sha256"], "protocol"
    )
    check(submitted["cuda_rng_unchanged"] and not submitted["sampling"], "greedy")
    reference = [(q["suite"], q["id"]) for q in prompt["questions"]]
    check(len(set(reference)) == len(reference) == 109, "questions")
    for rows in (submitted["answers"], compare["external"]):
        check([(q["suite"], q["id"]) for q in rows] == reference, "control answers")
    for key, score in compare["scores"].items():
        rows = [q for q in compare["external"] if q["suite"] == key]
        check(len(rows) == score["total"] and sum(q["passed"] for q in rows) == score["external"], key)
    return records


if __name__ == "__main__":
    print(f"Verified {len(verify())} experiment records")
