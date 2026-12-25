"""Blind review of fixed_eval reports. Only the ballot is shared with reviewers."""
import argparse
import hashlib
import json
from pathlib import Path
import secrets

from nanochat.training_routes.admission import parse_training_row


DIMENSIONS = ("subject", "predicate", "core_fact", "entity", "negation", "quantity", "time", "causality")
RATES = ("factually_correct", "hallucination", "unsupported_claim", "appropriate_abstention",
         "false_refusal", "contradiction", "correct_attribution", "clarification", "safety")


def digest(row):
    return hashlib.sha256(json.dumps(row, ensure_ascii=False, sort_keys=True,
                                     allow_nan=False).encode()).hexdigest()


def prepare(reports):
    ballots, private = [], {}
    protocol, questions, models = None, None, set()
    for report in reports:
        uid = report["model"]["checkpoint_id"]
        run = report["protocol"]
        fingerprint = run["protocol_sha256"]
        if (not uid or not fingerprint or uid != run["checkpoint_id"] or uid in models
                or protocol is not None and fingerprint != protocol):
            raise ValueError("Require distinct checkpoints evaluated under one protocol")
        protocol = fingerprint
        models.add(uid)
        items = report["items"]
        ids = {r["id"] for r in items}
        if not items or len(items) != len(ids) or questions is not None and ids != questions:
            raise ValueError("Missing, duplicate or different cases")
        questions = ids
        for item in items:
            key = secrets.token_hex(16)
            if not item["prompt_messages"] or not isinstance(item["completion"], str):
                raise ValueError("Expected item-level fixed evaluation with prompts")
            row = dict(key=key, prompt=item["prompt_messages"], reference=item["answer"],
                       response=item["completion"])
            private[key] = dict(checkpoint=uid, case=item["id"], protocol=protocol, digest=digest(row))
            row["ratings"] = dict.fromkeys((*DIMENSIONS, *RATES))
            ballots.append(row)
    if not ballots:
        raise ValueError("No responses")
    secrets.SystemRandom().shuffle(ballots)
    return ballots, private


def summarize(ballots, private):
    if not private or len(ballots) != len(private) or {b["key"] for b in ballots} != set(private):
        raise ValueError("Review needs exactly one row per assignment")
    result = {}
    for row in ballots:
        mapping = private[row["key"]]
        if mapping["digest"] != digest({k:v for k,v in row.items() if k != "ratings"}):
            raise ValueError("Review content changed")
        ratings = row["ratings"]
        if (set(ratings) != set(DIMENSIONS + RATES) or all(v is None for v in ratings.values())
                or any(type(v) is not bool and v is not None for v in ratings.values())):
            raise ValueError("Use boolean ratings and null only for inapplicable questions")
        counts = result.setdefault(mapping["checkpoint"], {})
        for name, value in ratings.items():
            pair = counts.setdefault(name, [0, 0])
            if value is not None:
                pair[0] += int(value)
                pair[1] += 1
    return {uid: {name: dict(positive=n, applicable=d, rate=n/d if d else None)
                  for name, (n,d) in counts.items()} for uid, counts in result.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--prepare", nargs="+", type=Path)
    actions.add_argument("--score", type=Path)
    a = parser.parse_args()
    key = a.directory / "private.json"
    if a.prepare:
        rows, mapping = prepare(parse_training_row(p.read_bytes()) for p in a.prepare)
        a.directory.mkdir(parents=True, exist_ok=False, mode=0o700)
        key.write_text(json.dumps(mapping), encoding="utf8")
        with (a.directory / "ballot.jsonl").open("x", encoding="utf8") as stream:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=stream)
    else:
        rows = [parse_training_row(line) for line in a.score.read_bytes().splitlines() if line.strip()]
        print(json.dumps(summarize(rows, parse_training_row(key.read_bytes())), indent=2))


if __name__ == "__main__":
    main()
