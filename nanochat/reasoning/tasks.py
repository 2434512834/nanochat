"""Independent admission checks for single-turn, trusted task records."""
import json
from pathlib import Path

from nanochat.rewards import score, validate
from nanochat.training_routes.admission import required_text
from .answer_verification import arithmetic_goal, verify_arithmetic_answer
from .scaling import normalize

SKILLS = ("decompose", "calculate", "check", "verify", "plan", "correct", "budget", "direct")


def accepted(row, text):
    if not text or not text.strip():
        return False
    goal = arithmetic_goal(row["prompt"])
    if goal and verify_arithmetic_answer(goal, text) != "passed":
        return False
    return score(row["verifier"], [{"role": "user", "content": row["prompt"]}],
                 text, row["answer"], row.get("environment", {})) == 1


def read_tasks(path, split, *, cold=False):
    rows = []
    seen = set()
    for line in Path(path).read_text(encoding="utf8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        prompt = required_text(row["prompt"], "prompt")
        answer = required_text(row["answer"], "reference")
        if row.get("split", split) != split or "messages" in row:
            raise ValueError("Wrong split or ambiguous prompt")
        key = normalize(prompt).casefold()
        if key in seen:
            raise ValueError("Duplicate prompt")
        seen.add(key)
        if row["verifier"] not in ("exact", "calculation", "evidence", "numeric_strict", "math", "process", "logic", "code"):
            raise ValueError("Use a deterministic task verifier")
        validate(row["verifier"], [{"role":"user", "content":prompt}], answer, row.get("environment", {}))
        if not accepted(row, answer):
            raise ValueError("Reference failed independent checks")
        if cold:
            if row.get("skill") not in SKILLS or not accepted(row, row.get("response")):
                raise ValueError("Unsupported skill or incorrect demonstration")
            if row["skill"] == "direct" and len(row["response"].strip().splitlines()) != 1:
                raise ValueError("Direct answers must be one line")
            required_text(row.get("teacher"), "teacher")
            if type(row.get("budget")) is not int or row["budget"] < 1:
                raise ValueError("Provide a positive response token budget")
        rows.append(row)
    if not rows:
        raise ValueError("Empty task set")
    return rows


def isolated(*splits):
    used = set()
    for rows in splits:
        keys = set()
        for row in rows:
            keys.add(("prompt", normalize(row["prompt"]).casefold()))
            for field in ("sample_id", "parent_id", "family_id", "group_id"):
                if row.get(field) is not None:
                    keys.add(("id", normalize(str(row[field])).casefold()))
        if used & keys:
            raise ValueError("Split leakage by prompt, family or provenance")
        used.update(keys)


def check_cold(stage, tok):
    from nanochat.training_routes.pipeline_audit import stage_sources
    train, dev = [], []
    for _, path, held in stage_sources(stage):
        rows = read_tasks(path, "validation" if held else "train", cold=True)
        for row in rows:
            if len(tok.encode(row["response"])) > row["budget"]:
                raise ValueError("Demonstration exceeds response budget")
        (dev if held else train).extend(rows)
    isolated(train, dev)
    if stage.get("require_all_skills"):
        for name, rows in (("train", train), ("validation", dev)):
            missing = set(SKILLS) - {r["skill"] for r in rows}
            if missing:
                raise ValueError(f"Missing cold-start skills in {name}: {sorted(missing)}")
